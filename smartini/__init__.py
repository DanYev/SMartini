import logging
import os
import warnings


def setup_logging(level=logging.INFO, force=False):
        """Configure root logging for scripts using smartini.

        By default, this only configures logging when no handlers are present.
        Set ``force=True`` to override existing handlers.
        """
        root_logger = logging.getLogger()
        if force or not root_logger.handlers:
                logging.basicConfig(
                        level=level,
                        format="%(levelname)s [%(filename)s:%(lineno)d] %(message)s",
                        force=force,
                )
        else:
                root_logger.setLevel(level)
        logging.getLogger("MDAnalysis").setLevel(logging.WARNING)
        warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                module=r"^MDAnalysis\.",
        )

try:
    from smartini import nonbonded, solver, topology
except ImportError:
    pass
try:
    from ._version import __version__
except ImportError:
    __version__ = "0.0.0+unknown"

# __all__ = ["solver", "topology", "partitioning", "__version__", "setup_logging"]
