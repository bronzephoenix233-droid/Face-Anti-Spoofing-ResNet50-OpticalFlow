from pathlib import Path

from PIL import Image

from face_antispoofing.data import build_manifest, read_manifest, write_manifest


def test_manifest_roundtrip(tmp_path: Path) -> None:
    live_dir = tmp_path / "dataset" / "train" / "live"
    spoof_dir = tmp_path / "dataset" / "val" / "spoof"
    live_dir.mkdir(parents=True)
    spoof_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(live_dir / "a.jpg")
    Image.new("RGB", (8, 8), "black").save(spoof_dir / "b.jpg")

    samples = build_manifest(tmp_path / "dataset")
    manifest = tmp_path / "manifest.csv"
    write_manifest(samples, manifest)

    train_samples = read_manifest(manifest, split="train")
    val_samples = read_manifest(manifest, split="val")
    assert len(train_samples) == 1
    assert len(val_samples) == 1
    assert train_samples[0].label == 1
    assert val_samples[0].label == 0
