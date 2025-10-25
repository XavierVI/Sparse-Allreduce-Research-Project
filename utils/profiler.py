import cProfile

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
    Stops the cProfiler and saves the profiling results to a file.
    """
    profiler.disable()
    profiler.dump_stats(filename)