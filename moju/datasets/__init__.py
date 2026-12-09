"""Optional dataset loaders (`moju[datasets]`)."""

from moju.datasets.pdebench import load_sample as load_pdebench_sample
from moju.datasets.the_well import load_sample as load_the_well_sample

__all__ = ["load_pdebench_sample", "load_the_well_sample"]
