from pathlib import Path

from physical_ai import bc

data = Path("data/ur5e/cup_plate")
original = bc.EpisodeDataset


def load_dataset(directory):
    dataset = original(directory)
    if Path(directory) == data / "train":
        if len(dataset.metadata) != 100:
            raise ValueError("Expected 100 training episodes")
        dataset.metadata = dataset.metadata[:25]
        dataset.offsets = dataset.offsets[:26]
    return dataset


bc.EpisodeDataset = load_dataset
bc.train(
    train_dir=str(data / "train"),
    val_dir=str(data / "val"),
    out="runs/ur5e/cup_plate/proprio_25",
    epochs=30,
    seed=0,
    use_proprio=True,
)
