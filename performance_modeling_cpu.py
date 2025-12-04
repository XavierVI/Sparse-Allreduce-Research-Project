"""
Performance Modeling for CPU Sparse All-Reduce

This script:
1. Loads your measured data from CSV files
2. Applies theoretical models using postal model parameters
3. Generates comparison plots (predicted vs measured)
4. Analyzes discrepancies

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path



DATA_DIR = '/home/dottydot/venv/parallel-proc/data'  
OUTPUT_DIR = 'plots'  
DEVICE = 'cpu'  
# =============================================================================
# Define Postal Model Parameters 
# =============================================================================

ALPHA_EAGER = 1.546e-6      # seconds (for messages <= 8192 bytes)
BETA_EAGER = 3.165e-10      # seconds/byte
ALPHA_REND = 4.141e-6       # seconds (for messages > 8192 bytes)
BETA_REND = 4.139e-11       # seconds/byte

EAGER_THRESHOLD = 8192      # bytes

def get_communication_params(bytes_per_message):
    """Select appropriate α and β based on message size."""
    if bytes_per_message <= EAGER_THRESHOLD:
        return ALPHA_EAGER, BETA_EAGER
    else:
        return ALPHA_REND, BETA_REND


# =============================================================================
# Define Theoretical Performance Models
# =============================================================================

def calculate_bytes_communicated(nnz, P):
    """
    Calculate bytes per message for sparse tensor.
    Each element: 8 bytes (float32 value) + 8 bytes (2 int32 indices) = 16 bytes
    """
    return nnz * 16  # 8 for value + 8 for 2D index


def predict_basic_time(P, nnz, alpha, beta):
    """
    Basic/Gather algorithm: gather to rank 0, reduce, broadcast
    
    Communication pattern:
    - Gather phase: (P-1) sends to rank 0
    - Broadcast phase: rank 0 sends to (P-1) processes
    
    Cost = 2(P-1)α + 2(P-1) * K * element_size * β
    where K is nnz (considering potential fill-in)
    
    Simplification: Cost ≈ 2(P-1)α + 2(P-1)Kβ
    """
    bytes_msg = calculate_bytes_communicated(nnz, P)
    
    # Gather phase: P-1 messages to rank 0
    gather_cost = (P - 1) * alpha + (P - 1) * bytes_msg * beta
    
    # Broadcast phase: P-1 messages from rank 0
    # For now, assume same nnz (conservative estimate)
    broadcast_cost = (P - 1) * alpha + (P - 1) * bytes_msg * beta
    
    return gather_cost + broadcast_cost


def predict_gather_time(P, nnz, alpha, beta):
    """
    Gather-based all-reduce: MPI_Gather + local reduction + MPI_Broadcast
    
    From your project equation 1:
    T_gather = 2(P-1)α + 3P²Kβ
    
    But this seems to be for dense operations. For sparse:
    T_gather ≈ 2(P-1)α + 2(P-1)Kβ * (element_size)
    """
    bytes_msg = calculate_bytes_communicated(nnz, P)
    
    # Using MPI collective gather/broadcast
    # Cost similar to basic but more efficient
    return 2 * (P - 1) * alpha + 2 * (P - 1) * bytes_msg * beta


def predict_ring_time(P, nnz, alpha, beta):
    """
    Ring all-reduce (without chunks): pass full tensor around ring
    
    Communication pattern:
    - P-1 rounds of send/recv
    - Each round: one message of size K
    
    Cost = (P-1)α + (P-1) * K * element_size * β
    """
    bytes_msg = calculate_bytes_communicated(nnz, P)
    
    return (P - 1) * alpha + (P - 1) * bytes_msg * beta


def predict_ring_chunked_time(P, nnz, alpha, beta):
    """
    Ring all-reduce with chunks (Baidu bandwidth-optimal)
    
    From your project equation 3:
    T_opt,ring = (P-1)α + 3((P²-P)/(2P))Kβ
    
    For sparse tensors with chunks:
    - Reduce-scatter phase: (P-1) exchanges
    - All-gather phase: (P-1) exchanges
    - Each exchange: K/P elements (chunked)
    
    Cost = 2(P-1)α + 2(P-1) * (K/P) * element_size * β
         = 2(P-1)α + 2(P-1)/P * K * element_size * β
    """
    bytes_msg = calculate_bytes_communicated(nnz, P)
    
    # Reduce-scatter + all-gather phases
    # Each phase: (P-1) rounds, each sending K/P elements
    total_alpha_cost = 2 * (P - 1) * alpha
    
    # Bandwidth: approximately 2(P-1)/P of data
    total_beta_cost = (2 * (P - 1) / P) * bytes_msg * beta
    
    return total_alpha_cost + total_beta_cost


def predict_gloo_time(P, nnz, alpha, beta):
    """
    Gloo's built-in sparse all-reduce
    Uses optimized algorithm (likely ring-based)
    """
    # Assume similar to ring chunked (MPI's optimization)
    return predict_ring_chunked_time(P, nnz, alpha, beta)


def predict_topk_time(P, nnz, alpha, beta):
    """
    TopK all-reduce: gather to rank 0, reduce, broadcast
    Similar communication pattern to basic algorithm
    """
    return predict_basic_time(P, nnz, alpha, beta)


def predict_dense_time(P, nnz, size, alpha, beta):
    """
    Dense MPI all-reduce
    Communicates full matrix regardless of sparsity
    """
    # Dense message size: full matrix
    bytes_msg = size * size * 4  # float32 = 4 bytes
    alpha_pred, beta_pred = get_communication_params(bytes_msg)
    
    # MPI all-reduce is typically optimized (tree or ring)
    # Conservative estimate: log(P) latency, bandwidth-optimal
    import math
    return math.log2(P) * alpha_pred + (2 * (P - 1) / P) * bytes_msg * beta_pred


PREDICTION_FUNCTIONS = {
    'basic_sparse_allreduce': predict_basic_time,
    'basic': predict_basic_time,  
    'gather_sparse_allreduce': predict_gather_time,
    'gather': predict_gather_time,  
    'ring_allreduce': predict_ring_time,
    'ring': predict_ring_time,  
    'ring_allreduce_with_chunks': predict_ring_chunked_time,
    'ring_allreduce_chunks': predict_ring_chunked_time,  
    'ringchunks': predict_ring_chunked_time,  
    'gloo_sparse_allreduce': predict_gloo_time,
    'gloo': predict_gloo_time,  
    'topk_allreduce': predict_topk_time,  # TopK uses gather-reduce-broadcast
    'topk': predict_topk_time,  
    'dense': predict_dense_time,
}


# =============================================================================
# Load Measured Data
# =============================================================================

def load_measured_data(data_dir=None, device=None):
    """
    Load all CSV files for CPU measurements.
    Expected format: world_size,size,nnz,timing
    """
    if data_dir is None:
        data_dir = DATA_DIR
    if device is None:
        device = DEVICE
        
    data_dir = Path(data_dir)
    measured_data = {}
    
    for csv_file in data_dir.glob(f'*_device-{device}.csv'):
        # Extract algorithm name from filename
        alg_name = csv_file.stem.split('_device-')[0]
        
        # Remove _timings suffix if present
        alg_name = alg_name.replace('_timings', '')
        
        try:
            df = pd.read_csv(csv_file)
            
            # Debug: print columns for first file
            if not measured_data:
                print(f"CSV columns found: {list(df.columns)}")
            
            # Check if expected columns exist
            expected_cols = ['world_size', 'nnz', 'timing']
            missing_cols = [col for col in expected_cols if col not in df.columns]
            if missing_cols:
                print(f"Warning: {csv_file.name} missing columns: {missing_cols}")
                print(f"  Available columns: {list(df.columns)}")
                continue
            
            measured_data[alg_name] = df
            print(f"Loaded {len(df)} measurements for {alg_name}")
        except Exception as e:
            print(f"Error loading {csv_file}: {e}")
    
    return measured_data


# =============================================================================
# Generate Predictions
# =============================================================================

def generate_predictions(measured_data):
    """
    Generate predicted times for all measured configurations.
    """
    predictions = {}
    
    for alg_name, df in measured_data.items():
        if alg_name not in PREDICTION_FUNCTIONS:
            print(f"Warning: No prediction function for {alg_name}")
            continue
        
        pred_func = PREDICTION_FUNCTIONS[alg_name]
        predicted_times = []
        
        for _, row in df.iterrows():
            P = int(row['world_size'])
            nnz = int(row['nnz'])
            
            # Get size if available, otherwise infer from nnz and sparsity
            if 'size' in df.columns:
                size = int(row['size'])
            else:
                # Assume square matrix, estimate size from nnz
                # This is a fallback - may not be accurate
                size = int(np.sqrt(nnz * 100))  # Assume ~1% sparsity as default
                print(f"Warning: 'size' column missing for {alg_name}, estimating size={size} from nnz={nnz}")
            
            # Determine bytes and get appropriate parameters
            if alg_name == 'dense':
                bytes_msg = size * size * 4
                pred_time = pred_func(P, nnz, size, *get_communication_params(bytes_msg))
            else:
                bytes_msg = calculate_bytes_communicated(nnz, P)
                alpha, beta = get_communication_params(bytes_msg)
                pred_time = pred_func(P, nnz, alpha, beta)
            
            predicted_times.append(pred_time * 1000)  # Convert to ms
        
        # Add predictions to dataframe
        df_with_pred = df.copy()
        df_with_pred['predicted'] = predicted_times
        predictions[alg_name] = df_with_pred
    
    return predictions


# =============================================================================
# Create Comparison Plots
# =============================================================================

def plot_comparison_by_process_count(predictions, output_dir=None):
    """
    Create plots comparing predicted vs measured for each algorithm and P.
    Similar to Assignment #3 Figure 2.
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
        
    os.makedirs(output_dir, exist_ok=True)
    
    for alg_name, df in predictions.items():
        # Get unique process counts
        process_counts = sorted(df['world_size'].unique())
        
        for P in process_counts:
            df_p = df[df['world_size'] == P].copy()
            
            # Group by nnz and take mean of timings
            measured_grouped = df_p.groupby('nnz')['timing'].mean()
            predicted_grouped = df_p.groupby('nnz')['predicted'].mean()
            
            nnz_values = measured_grouped.index.values
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot measured
            ax.loglog(nnz_values, measured_grouped.values, 'o-', 
                     label=f'{alg_name} (Measured)', 
                     linewidth=2, markersize=8, color='blue')
            
            # Plot predicted
            ax.loglog(nnz_values, predicted_grouped.values, 
                     label=f'{alg_name} (Model)', 
                     linewidth=2, linestyle='--', color='red')
            
            ax.set_xlabel('Number of Non-zeros (nnz)', fontsize=12)
            ax.set_ylabel('Time (ms)', fontsize=12)
            ax.set_title(f'{alg_name}: Model vs Measured (P={P} processes)', 
                        fontsize=14)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            filename = f'{output_dir}/{alg_name}_p{P}_comparison.png'
            plt.savefig(filename, dpi=300)
            plt.close()
            print(f"Saved plot: {filename}")


def plot_comparison_by_sparsity(predictions, output_dir=None):
    """
    Create plots showing how prediction error varies with sparsity.
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
        
    os.makedirs(output_dir, exist_ok=True)
    
    for alg_name, df in predictions.items():
        # Calculate sparsity percentage
        # If 'size' column exists, use it; otherwise skip sparsity analysis
        if 'size' not in df.columns:
            print(f"Skipping sparsity analysis for {alg_name} (no 'size' column)")
            continue
            
        df['sparsity'] = df['nnz'] / (df['size'] ** 2) * 100
        
        # Calculate relative error
        df['relative_error'] = (df['predicted'] - df['timing']).abs() / df['timing'] * 100
        
        # Plot for each process count
        process_counts = sorted(df['world_size'].unique())
        
        fig, axes = plt.subplots(1, len(process_counts), figsize=(6*len(process_counts), 5))
        if len(process_counts) == 1:
            axes = [axes]
        
        for idx, P in enumerate(process_counts):
            df_p = df[df['world_size'] == P]
            
            # Group by sparsity
            error_by_sparsity = df_p.groupby('sparsity')['relative_error'].mean()
            
            axes[idx].semilogx(error_by_sparsity.index, error_by_sparsity.values, 
                              'o-', linewidth=2, markersize=6)
            axes[idx].set_xlabel('Sparsity (%)', fontsize=12)
            axes[idx].set_ylabel('Relative Error (%)', fontsize=12)
            axes[idx].set_title(f'P={P}', fontsize=12)
            axes[idx].grid(True, alpha=0.3)
        
        plt.suptitle(f'{alg_name}: Prediction Error vs Sparsity', fontsize=14)
        plt.tight_layout()
        filename = f'{output_dir}/{alg_name}_error_analysis.png'
        plt.savefig(filename, dpi=300)
        plt.close()
        print(f"Saved error analysis: {filename}")


# =============================================================================
# Analyze Discrepancies
# =============================================================================

def analyze_prediction_errors(predictions):
    """
    Calculate and report prediction errors.
    """
    print("\n" + "="*80)
    print("PREDICTION ERROR ANALYSIS")
    print("="*80 + "\n")
    
    for alg_name, df in predictions.items():
        # Calculate relative errors
        df['relative_error'] = ((df['predicted'] - df['timing']).abs() / df['timing']) * 100
        
        mean_error = df['relative_error'].mean()
        median_error = df['relative_error'].median()
        max_error = df['relative_error'].max()
        
        print(f"\n{alg_name}:")
        print(f"  Mean relative error:   {mean_error:.1f}%")
        print(f"  Median relative error: {median_error:.1f}%")
        print(f"  Max relative error:    {max_error:.1f}%")
        
        # Find worst predictions
        worst_cases = df.nlargest(3, 'relative_error')[
            ['world_size', 'nnz', 'timing', 'predicted', 'relative_error']
        ]
        print(f"\n  Worst predictions:")
        for _, row in worst_cases.iterrows():
            print(f"    P={int(row['world_size'])}, nnz={int(row['nnz'])}: "
                  f"measured={row['timing']:.2f}ms, "
                  f"predicted={row['predicted']:.2f}ms, "
                  f"error={row['relative_error']:.1f}%")
    
    print("\n" + "="*80 + "\n")


def identify_model_breakdown(predictions):
    """
    Identify where the model breaks down most severely.
    """
    print("\n" + "="*80)
    print("MODEL BREAKDOWN ANALYSIS")
    print("="*80 + "\n")
    
    for alg_name, df in predictions.items():
        df['relative_error'] = ((df['predicted'] - df['timing']).abs() / df['timing']) * 100
        
        print(f"\n{alg_name}:")
        
        # Error by process count
        print(f"\n  Error by process count:")
        for P in sorted(df['world_size'].unique()):
            error_p = df[df['world_size'] == P]['relative_error'].mean()
            print(f"    P={P}: {error_p:.1f}%")
        
        # Error by sparsity range (only if 'size' column exists)
        if 'size' in df.columns:
            df['sparsity'] = df['nnz'] / (df['size'] ** 2) * 100
            print(f"\n  Error by sparsity range:")
            bins = [0, 1, 5, 10, 50, 100]
            df['sparsity_bin'] = pd.cut(df['sparsity'], bins=bins)
            for bin_range in df['sparsity_bin'].unique().dropna():
                error_bin = df[df['sparsity_bin'] == bin_range]['relative_error'].mean()
                print(f"    {bin_range}: {error_bin:.1f}%")
        else:
            # Show error by nnz ranges instead
            print(f"\n  Error by nnz range:")
            df['nnz_bin'] = pd.qcut(df['nnz'], q=4, duplicates='drop')
            for bin_range in df['nnz_bin'].unique().dropna():
                error_bin = df[df['nnz_bin'] == bin_range]['relative_error'].mean()
                print(f"    {bin_range}: {error_bin:.1f}%")
    
    print("\n" + "="*80 + "\n")


# =============================================================================
#  Main Execution
# =============================================================================

def main():
    print("="*80)
    print("CPU SPARSE ALL-REDUCE PERFORMANCE MODELING")
    print("="*80 + "\n")
    
    print(f"Configuration:")
    print(f"  Data directory: {DATA_DIR}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Device: {DEVICE}\n")
    
    # Step 1: Load measured data
    print("Step 1: Loading measured data...")
    measured_data = load_measured_data()
    print(f"Loaded data for {len(measured_data)} algorithms\n")
    
    if not measured_data:
        print("ERROR: No data found! Make sure you have CSV files in data/ directory")
        return
    
    # Step 2: Generate predictions
    print("Step 2: Generating predictions...")
    predictions = generate_predictions(measured_data)
    print(f"Generated predictions for {len(predictions)} algorithms\n")
    
    # Step 3: Create plots
    print("Step 3: Creating comparison plots...")
    plot_comparison_by_process_count(predictions)
    plot_comparison_by_sparsity(predictions)
    print("Plots saved to plots/ directory\n")
    
    # Step 4: Analyze errors
    print("Step 4: Analyzing prediction errors...")
    analyze_prediction_errors(predictions)
    
    # Step 5: Identify model breakdown
    print("Step 5: Identifying where model breaks down...")
    identify_model_breakdown(predictions)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nNext steps:")
    print("1. Check plots/ directory for comparison figures")
    print("2. Review error analysis to understand model limitations")
    print("3. Add discussion of discrepancies to your project report")
    print("4. Consider model improvements (see error patterns)")


if __name__ == "__main__":
    main()