"""mr-governor RunStore adapter: run records, artifacts and checkpoints on a shared volume."""

from importlib.metadata import version

from governor_runstore_fs.store import TEMP_PREFIX, TREE_DIRS, FsRunStore

__version__ = version("governor-runstore-fs")

__all__ = ["TEMP_PREFIX", "TREE_DIRS", "FsRunStore", "__version__"]
