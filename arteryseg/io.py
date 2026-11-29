"""Load volumes: NIfTI, NRRD/MHA (via SimpleITK), a DICOM folder, or a .zip of any of these."""
from pathlib import Path
import tempfile
import zipfile

import nibabel as nib
import numpy as np

NIFTI_EXT = (".nii", ".nii.gz")
SITK_EXT = (".nrrd", ".nhdr", ".mha", ".mhd")  # read with SimpleITK, converted to a NIfTI affine
VOLUME_EXT = NIFTI_EXT + SITK_EXT


def is_volume(p: Path) -> bool:
    return p.name.lower().endswith(VOLUME_EXT)


def _sitk_to_nifti(image) -> nib.Nifti1Image:
    """SimpleITK image -> in-memory NIfTI. SimpleITK writes the LPS->RAS affine correctly."""
    import SimpleITK as sitk

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "v.nii"
        sitk.WriteImage(image, str(out))
        n = nib.load(str(out))
        return nib.Nifti1Image(np.asarray(n.dataobj), n.affine)


def read_volume(path) -> nib.Nifti1Image:
    """Any supported single-file volume as a NIfTI image, keeping its data type (labels stay integer).
    NIfTI files are returned lazily (not read into memory)."""
    p = Path(path)
    if p.name.lower().endswith(NIFTI_EXT):
        return nib.load(str(p))
    if p.name.lower().endswith(SITK_EXT):
        import SimpleITK as sitk

        return _sitk_to_nifti(sitk.ReadImage(str(p)))
    raise ValueError(f"unsupported volume format: {p.name}")


def _in_memory(img: nib.Nifti1Image) -> nib.Nifti1Image:
    if len(img.shape) != 3:
        raise ValueError(f"Expected a 3D CT volume, got shape {img.shape}")
    return nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine)


def load_dicom_dir(root: Path) -> nib.Nifti1Image:
    """Read the DICOM series with the most slices found anywhere under `root`."""
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    best = None
    for d in sorted({p.parent for p in Path(root).rglob("*") if p.is_file()}):
        for sid in reader.GetGDCMSeriesIDs(str(d)) or []:
            files = reader.GetGDCMSeriesFileNames(str(d), sid)
            if best is None or len(files) > len(best):
                best = files
    if not best:
        raise FileNotFoundError(f"No DICOM series found under {root}")
    print(f"DICOM: using largest series ({len(best)} slices) in {Path(best[0]).parent}", flush=True)
    reader.SetFileNames(best)
    return _in_memory(_sitk_to_nifti(reader.Execute()))


def load_ct(path) -> nib.Nifti1Image:
    """Return the scan as an in-memory float32 HU volume with its affine."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(p) as z:
                z.extractall(td)
            return load_ct(td)
    if p.is_dir():
        files = [q for q in p.rglob("*") if q.is_file()]
        vols = sorted(q for q in files if is_volume(q)
                      and "label" not in q.name.lower() and "seg" not in q.name.lower())
        if vols and len(files) <= 10:  # a folder holding a volume file, not a DICOM series
            return load_ct(vols[0])
        return load_dicom_dir(p)
    return _in_memory(read_volume(p))
