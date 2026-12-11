# Post-processing unit tests

The tests use synthetic NIfTI masks and do not require
clinical images, trained model weights, or a GPU.

## Running the tests

From the repository root:

    python -m pip install -r requirements.txt pytest
    python -m pytest -v

## Test coverage

- Retention of the two largest connected components.
- Majority-label correction within retained components.
- Removal of small disconnected components.
- Preservation of the NIfTI affine.
- Handling of empty segmentation masks.

## Verified local environment

- OS: Windows
- Python: 3.9.13
- NumPy: 2.0.2
- SciPy: 1.13.1
- NiBabel: 5.3.3
- pytest: 8.4.2

Local test result: 2 passed.

These tests verify basic post-processing behavior.
They do not establish clinical segmentation accuracy
or validate the complete inference pipeline.
