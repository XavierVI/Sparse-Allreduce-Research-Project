import cProfile
import pstats
import io
import os

"""
This module will provide functions to profile the performance
of the algorithms.

"""

def init_profiler() -> cProfile.Profile:
    """
    Initializes the cProfiler. Once started, it will track all function calls
    and their execution times automatically.
    """
    profiler = cProfile.Profile()
    profiler.enable()
    return profiler

def stop_profiler(profiler: cProfile.Profile, filename: str):
    """
    Stops the cProfiler and appends the profiling results to a file.
    If the file exists, it will merge the stats with existing data.
    """
    profiler.disable()
    
    # Check if file already exists
    if os.path.exists(filename):
        # Load existing stats and add new stats to them
        existing_stats = pstats.Stats(filename)
        new_stats = pstats.Stats(profiler)
        existing_stats.add(new_stats)
        existing_stats.dump_stats(filename)
    else:
        # Create new stats file
        profiler.dump_stats(filename)


if __name__ == "__main__":
    """
    Running this script will read and parse all profiler output files.
    It will combine and save the results to a single output file.
    """
    profiler_files = [
        f for f in os.listdir(".") if f.endswith(".prof")
    ]

    if not profiler_files:
        print("No profile files found.")
        exit(0)

    # Combine all stats into one
    combined_stats = None
    for prof_file in profiler_files:
        file_path = os.path.join(".", prof_file)
        if combined_stats is None:
            combined_stats = pstats.Stats(file_path)
        else:
            combined_stats.add(file_path)
    
    # Save to output file
    output_file = "./profiler_results.txt"
    with open(output_file, 'w') as f:
        # Redirect stdout to file and use the combined_stats directly
        combined_stats.stream = f
        
        f.write("=" * 80 + "\n")
        f.write("COMBINED PROFILING RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("Top 20 functions by cumulative time:\n")
        f.write("-" * 80 + "\n")
        combined_stats.sort_stats('cumulative').print_stats(20)
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Top 20 functions by total time:\n")
        f.write("-" * 80 + "\n")
        combined_stats.sort_stats('tottime').print_stats(20)
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Top 20 functions by number of calls:\n")
        f.write("-" * 80 + "\n")
        combined_stats.sort_stats('ncalls').print_stats(20)
    
    print(f"Profiling results saved to: {output_file}")
    print(f"Combined {len(profiler_files)} profile file(s)")
