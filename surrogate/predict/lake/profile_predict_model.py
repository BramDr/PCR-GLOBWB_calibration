import pathlib as pl
import pstats
import cProfile

import torch

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from predict.utils.SequentialModelPredicter import SequentialModelPredicter
from predict.utils.store_outputs import store_outputs


setup_dir = pl.Path("../../setup/lake/saves")
train_dir = pl.Path("../../train/lake/saves")
out_file = pl.Path("profile_stats.txt")
sizes_subdir = pl.Path("sizes")
gpu = 0
subset = "test"
size = "128"

sample_size = 32
sequence_size = 512

# Load template model
train_sizes_dir = train_dir / sizes_subdir
sizes = [d.stem for d in train_sizes_dir.iterdir() if d.is_dir()]
sizes = sorted(sizes)

# Load template model
train_sizes_dir = train_dir / sizes_subdir
train_size_dir = train_sizes_dir / sizes[0]
model = SurrogateModel.load(save_dir=train_size_dir, gpu=gpu)

# Load x data
setup_subset_dir = setup_dir / subset
setup_dataset_dir = setup_subset_dir / "input"
data = AMData().load(
    directories=[setup_dataset_dir], features=model.input_features
)
x = torch.from_numpy(data.array)
x_meta = data.meta
samples = torch.from_numpy(x_meta["samples"])

# Transform x data
for feature_index, transformer in enumerate(model.input_transformers.values()):
    tensor = x[..., [feature_index]]
    tensor = transformer.transform(data=tensor)
    x[..., [feature_index]] = tensor

# Load model
train_sizes_dir = train_dir / sizes_subdir
train_size_dir = train_sizes_dir / size
model = SurrogateModel.load(save_dir=train_size_dir, gpu=gpu)

# Setup predicter
predicter = SequentialModelPredicter(
    model=model, sample_size=sample_size, sequence_size=sequence_size, gpu=gpu
)

# Predict
y, hidden, cell = predicter.run(x=x, samples=samples, verbose=0)
# Run
cProfile.run(
    "predicter.run(x=x,\
              samples=samples)",
    filename=out_file,
)

# load stats
stats = pstats.Stats(str(out_file))
stats.sort_stats(pstats.SortKey.TIME)
stats.print_stats(0.1)
stats.sort_stats(pstats.SortKey.CUMULATIVE)
stats.print_stats(0.1)
