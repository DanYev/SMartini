"""Utility wrappers and functions

Description:
    This module provides utility functions and decorators for the smartini workflow.
    It includes decorators for timing and memory profiling functions, a context manager
    for changing the working directory, and helper functions for cleaning directories and
    detecting CUDA availability.

Requirements:
    - Python 3.x

Author: DY
Date: YYYY-MM-DD
"""

import logging
import os
import signal
import subprocess as sp
import shutil
import time
import tracemalloc
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

def get_logger(name="smartini"):
    """Get the configured logger instance.
    
    Since logging is now configured in smartini.__init__.py, this function
    simply returns the already-configured logger instance.
    
    Parameters
    ----------
    name : str, optional
        Logger name (default: "smartini")
        
    Returns
    -------
    logging.Logger
        The configured logger instance
    """
    return logging.getLogger(name)


# Backward compatibility - provide logger at module level
# For new code, prefer: from smartini.utils import get_logger; logger = get_logger()
logger = get_logger()


def timeit(*args, **kwargs) -> Callable[..., Any]:
    """Backwards-compatible timeit decorator"""
    # If called with no args, it's being used as @timeit
    if len(args) == 0:
        return _timeit(**kwargs)
    # If first arg is a function, it's being used as @timeit
    if len(args) == 1 and callable(args[0]):
        return _timeit()(args[0])
    # If first arg is a level, it's being used as @timeit(level=...)
    if len(args) == 1 and isinstance(args[0], int):
        return _timeit(level=args[0])
    # New style with explicit parameters
    return _timeit(*args, **kwargs)


def _timeit(level=logging.DEBUG, unit='s'):
    """Decorator to measure and log execution time of a function, with adjustable log level and time unit.
    
    Args:
        level (int): Logging level (default: logging.DEBUG)
        unit (str): Time unit to display. Options:
            - 'ms': milliseconds
            - 's': seconds (default)
            - 'm': minutes
            - 'auto': automatically choose best unit
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            end_time = time.perf_counter()
            execution_time = end_time - start_time
            # Convert to requested unit
            if unit == 'ms' or (unit == 'auto' and execution_time < 1):
                display_time = execution_time * 1000
                unit_str = 'milliseconds'
            elif unit == 'm' or (unit == 'auto' and execution_time > 60):
                display_time = execution_time / 60
                unit_str = 'minutes'
            else:  # seconds is default
                display_time = execution_time
                unit_str = 'seconds'
            logger.log(
                level,
                "Function '%s.%s' executed in %.6f %s",
                func.__module__,
                func.__name__,
                display_time,
                unit_str,
            )
            return result
        return wrapper
    return decorator


def memprofit(*args, **kwargs) -> Callable[..., Any]:
    """Backwards-compatible memory profiling decorator"""
    # If called with no args, it's being used as @memprofit
    if len(args) == 0:
        return _memprofit(**kwargs)
    
    # If first arg is a function, it's being used as @memprofit
    if len(args) == 1 and callable(args[0]):
        return _memprofit()(args[0])
        
    # If first arg is a level, it's being used as @memprofit(level=...)
    if len(args) == 1 and isinstance(args[0], int):
        return _memprofit(level=args[0])
    
    # New style with explicit parameters
    return _memprofit(*args, **kwargs)


def _memprofit(level=logging.DEBUG):
    """Decorator to profile and log the memory usage of a function."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            tracemalloc.start()  # Start memory tracking
            result = func(*args, **kwargs)  # Execute the function
            current, peak = tracemalloc.get_traced_memory()  # Get memory usage
            logger.log(
                level,
                "Memory usage after executing '%s.%s': %.2f MB, Peak: %.2f MB",
                func.__module__,
                func.__name__,
                current / 1024**2,
                peak / 1024**2,
            )
            tracemalloc.stop()  # Stop memory tracking
            return result
        return wrapper
    return decorator


@contextmanager
def cd(newdir):
    """
    Context manager to temporarily change the current working directory.

    Parameters:
        newdir (str or Path): The target directory to change into.

    Yields:
        None. After the context, reverts to the original directory.
    """
    prevdir = Path.cwd()
    os.chdir(newdir)
    logger.info("Changed working directory to: %s", newdir)
    try:
        yield
    finally:
        os.chdir(prevdir)


def clean_dir(directory=".", pattern="#*"):
    """
    Remove files matching a specific pattern from a directory.

    Parameters:
        directory (str or Path, optional): Directory to search (default: current directory).
        pattern (str, optional): Glob pattern for files to remove (default: "#*").
    """
    directory = Path(directory)
    for file_path in directory.glob(pattern):
        if file_path.is_file():
            file_path.unlink()


def _kwargs_to_str(hyphen="-", **kwargs):
    return " ".join([f"{hyphen}{key} {value}" for key, value in kwargs.items()])


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


_GMX_RUNNABLE_CACHE: dict[tuple[str, int, int], bool] = {}


def _gmx_env(resolved: str | Path) -> dict[str, str]:
    run_env = os.environ.copy()
    if Path(resolved).name == "gmx_mpi":
        # OpenMPI builds without SLURM PMIx abort when SLURM/PMI vars are set
        for key in list(run_env.keys()):
            if key.startswith(("SLURM_", "PMI_", "PMIX_", "OMPI_", "PRTE_", "I_MPI_", "HYDRA_")):
                run_env.pop(key, None)
    return run_env


def _is_runnable_gmx(path: Path) -> bool:
    if not _is_executable(path):
        return False
    resolved = path.resolve()
    try:
        st = resolved.stat()
    except OSError:
        return False
    cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    if cache_key in _GMX_RUNNABLE_CACHE:
        return _GMX_RUNNABLE_CACHE[cache_key]
    try:
        res = sp.run(
            [str(resolved), "--version"],
            env=_gmx_env(resolved),
            stdout=sp.DEVNULL,
            stderr=sp.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, sp.TimeoutExpired) as exc:
        logger.warning("Skipping unusable GROMACS executable %s (%s)", resolved, exc)
        _GMX_RUNNABLE_CACHE[cache_key] = False
        return False
    if res.returncode == 0:
        _GMX_RUNNABLE_CACHE[cache_key] = True
        return True
    logger.warning(
        "Skipping unusable GROMACS executable %s (exit code %s)",
        resolved,
        res.returncode,
    )
    _GMX_RUNNABLE_CACHE[cache_key] = False
    return False


def _default_gmx_search_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_var, suffix in (
        ("GMXBIN", ""),
        ("GMXPREFIX", "bin"),
        ("GROMACS_HOME", "bin"),
        ("CONDA_PREFIX", "bin"),
    ):
        raw = os.environ.get(env_var)
        if raw:
            p = Path(raw).expanduser()
            dirs.append(p / suffix if suffix else p)

    dirs.extend(
        [
            Path("/usr/local/gromacs/bin"),
            Path.home() / "gromacs" / "bin",
            Path.home() / ".local" / "bin",
        ]
    )

    for base_str, patterns in (
        ("/opt", ("gromacs*/bin",)),
        ("/packages/apps", ("gromacs*/bin", "gromacs*/*/bin")),
        ("/packages/apps/spack", ("*/opt/spack/*/*/gromacs*/bin",)),
    ):
        base = Path(base_str)
        if not base.is_dir():
            continue
        for pattern in patterns:
            matches = sorted(base.glob(pattern), reverse=True)
            dirs.extend(m for m in matches if m.is_dir())
    return dirs


def find_gmx(
    gmx_callable: Optional[str] = None,
    search_dirs: Optional[Sequence[Path]] = None,
) -> Optional[str]:
    """Search for a usable GROMACS executable (``gmx`` or ``gmx_mpi``).

    Order of search:
    1. Explicit ``gmx_callable`` (or ``SM_GMX`` / ``CFG.gmx_callable``), then
       ``gmx`` and ``gmx_mpi`` as direct executable paths or on ``PATH``.
    2. Environment bin dirs (``GMXBIN``, ``GMXPREFIX/bin``, ``GROMACS_HOME/bin``,
       ``CONDA_PREFIX/bin``) and common install locations (or ``search_dirs``
       when supplied).
    """
    if gmx_callable is None:
        env_gmx = os.environ.get("SM_GMX", "").strip()
        if env_gmx:
            gmx_callable = env_gmx
        else:
            from .config import CFG

            gmx_callable = CFG.gmx_callable

    candidates: list[str] = []
    for name in (gmx_callable, "gmx", "gmx_mpi"):
        if name and name not in candidates:
            candidates.append(name)

    for cand in candidates:
        cand_path = Path(cand).expanduser()
        if cand_path.is_absolute() or os.sep in cand:
            if _is_runnable_gmx(cand_path):
                return str(cand_path.resolve())
        else:
            found = shutil.which(cand)
            if found and _is_runnable_gmx(Path(found)):
                return found

    dirs = list(search_dirs) if search_dirs is not None else _default_gmx_search_dirs()
    for d in dirs:
        if not d.is_dir():
            continue
        for exe_name in ("gmx", "gmx_mpi"):
            exe = d / exe_name
            if _is_runnable_gmx(exe):
                return str(exe.resolve())
    return None


def format_gmx_not_found_message(gmx_callable: str = "gmx") -> str:
    """Return an actionable error message when GROMACS cannot be located."""
    return (
        f"GROMACS executable ('{gmx_callable}', 'gmx', or 'gmx_mpi') was not found "
        "on PATH or in common install locations.\n"
        "Suggestions:\n"
        "  1. Load an HPC module:  module avail gromacs && module load gromacs\n"
        "  2. Source a local install:  source /path/to/gromacs/bin/GMXRC\n"
        "  3. Install via conda:  conda install -c conda-forge gromacs\n"
        "  4. Specify the binary explicitly with --gmx /path/to/gmx, "
        "SM_GMX=/path/to/gmx, or gmx_callable in config.yaml / config.yml"
    )


def gmx(command, gmx_callable=None, **kwargs):
    """Execute a GROMACS command."""
    clinput = kwargs.pop("clinput", None)
    cltext = kwargs.pop("cltext", True)

    requested = gmx_callable
    if requested is None:
        from .config import CFG

        requested = os.environ.get("SM_GMX", "").strip() or CFG.gmx_callable

    resolved = find_gmx(requested)
    if resolved is None:
        raise FileNotFoundError(format_gmx_not_found_message(requested))
    if resolved != requested and shutil.which(requested) != resolved:
        logger.info("%s not found on PATH; using %s", requested, resolved)

    argv = [resolved, *command.split(), *_kwargs_to_str(**kwargs).split()]
    run_env = _gmx_env(resolved)

    try:
        sp.run(argv, input=clinput, text=cltext, check=True, env=run_env)
    except sp.CalledProcessError as e:
        logger.error("GROMACS command failed with exit code %s", e.returncode)
        if e.returncode == -signal.SIGILL:
            logger.error(
                "SIGILL usually indicates a CPU instruction-set (SIMD) mismatch in %s. "
                "Load a compatible GROMACS module or specify --gmx / SM_GMX.",
                resolved,
            )
        raise


def get_ntomp():
    """Detect number of available CPU cores for OpenMP threads."""
    env_ntomp = os.environ.get("OMP_NUM_THREADS")
    if env_ntomp:
        try:
            ntomp_val = int(env_ntomp)
            logger.info("Using OMP_NUM_THREADS=%s from environment", ntomp_val)
            return ntomp_val
        except ValueError:
            logger.warning("Invalid OMP_NUM_THREADS value: %s", env_ntomp)

    slurm_ntasks = os.environ.get("SLURM_NTASKS")
    slurm_cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_ntasks and slurm_cpus_per_task:
        try:
            ntasks = int(slurm_ntasks)
            cpus_per_task = int(slurm_cpus_per_task)
            total_cores = ntasks * cpus_per_task
            logger.info(
                "SLURM allocation: %s tasks × %s cpus/task = %s total cores",
                ntasks,
                cpus_per_task,
                total_cores,
            )
            return total_cores
        except ValueError:
            logger.warning(
                "Invalid SLURM values - ntasks: %s, cpus_per_task: %s",
                slurm_ntasks,
                slurm_cpus_per_task,
            )

    if slurm_cpus_per_task:
        try:
            ntomp_val = int(slurm_cpus_per_task)
            logger.info("Using SLURM_CPUS_PER_TASK=%s (no ntasks found)", ntomp_val)
            return ntomp_val
        except ValueError:
            logger.warning("Invalid SLURM_CPUS_PER_TASK value: %s", slurm_cpus_per_task)

    slurm_nprocs = os.environ.get("SLURM_NPROCS")
    if slurm_nprocs:
        try:
            ntomp_val = int(slurm_nprocs)
            logger.info("Using SLURM_NPROCS=%s from SLURM allocation", ntomp_val)
            return ntomp_val
        except ValueError:
            logger.warning("Invalid SLURM_NPROCS value: %s", slurm_nprocs)

    pbs_ncpus = os.environ.get("PBS_NCPUS") or os.environ.get("NCPUS")
    if pbs_ncpus:
        try:
            ntomp_val = int(pbs_ncpus)
            logger.info("Using PBS_NCPUS/NCPUS=%s from PBS allocation", ntomp_val)
            return ntomp_val
        except ValueError:
            logger.warning("Invalid PBS_NCPUS/NCPUS value: %s", pbs_ncpus)

    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="utf-8") as f:
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="utf-8") as f:
            period = int(f.read().strip())
        if quota > 0 and period > 0:
            ntomp_val = max(1, quota // period)
            logger.info("Using cgroup CPU quota: %s cores available", ntomp_val)
            return ntomp_val
    except (FileNotFoundError, ValueError, PermissionError):
        pass

    try:
        import multiprocessing

        total_cores = multiprocessing.cpu_count()
        logger.warning("No job scheduler detected. Found %s total system cores.", total_cores)
        logger.warning("This may cause oversubscription on shared systems.")
        logger.warning("Consider setting OMP_NUM_THREADS explicitly for your allocation.")
        logger.info("Defaulting to ntomp=1 for safety on shared systems")
        return 1
    except Exception:
        logger.warning("Could not detect CPU cores, defaulting to ntomp=1")
        return 1
