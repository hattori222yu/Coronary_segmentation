import numpy as np
import nibabel as nib
from postprocess import process_single_file

def test_components_and_majority(tmp_path):
    a = np.zeros((12,12,12), dtype=np.uint8)
    a[1:4,1:4,1:4] = 1
    a[1,1,1] = 2
    a[6:8,6:8,6:8] = 2
    a[10,10,10] = 1
    affine = np.diag([0.5,0.5,1.,1.])
    f = tmp_path / 'case.nii.gz'
    nib.save(nib.Nifti1Image(a, affine), f)
    out = tmp_path / 'out'; out.mkdir()
    r = process_single_file(f, out)
    assert r['status'] == 'ok'
    assert (r['n_before'], r['n_after']) == (3,2)
    img = nib.load(out / f.name)
    b = img.get_fdata()
    assert np.count_nonzero(b == 1) == 27
    assert np.count_nonzero(b == 2) == 8
    assert b[10,10,10] == 0
    np.testing.assert_allclose(img.affine, affine)

def test_empty(tmp_path):
    f = tmp_path / 'empty.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros((3,3,3),dtype=np.uint8), np.eye(4)), f)
    out = tmp_path / 'out'; out.mkdir()
    assert process_single_file(f,out)['status'] == 'skip'
    assert not nib.load(out/f.name).get_fdata().any()
