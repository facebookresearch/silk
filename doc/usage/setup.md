# Setup

The following will create a new environment and install all dependencies required for SiLK.

```bash
make conda_env_init
conda activate silk
make dev_install
make conda_update
```

Then, assets (cached datasets, pre-trained model, ...) have to be downloaded using
```bash
./bin/public-pull-assets
```

Asset file which are not required for download can be removed from the `assets/public-assets.txt` file before running the above command.

The assets are structured as such.
* `assets/datasets` contains datasets metadata, and cached hpatches datasets.
* `assets/models` contains the model checkpoints used for all experiments mentioned in the paper.
    * `assets/models/silk/analysis/alpha/pvgg-4.ckpt` is the default model weights.
    * `assets/models/silk/analysis/*/` folders correspond to different result tables from the paper.
    * `assets/models/superpoint/*.ckpt` contains our reproduced SuperPoint model weights.
* `assets/results` contains json files of the results of every experiments mentioned in the paper.
* `assets/tests` are files required to run the unit tests and check procedures.


Once the environement is ready, please run the following to test if things works fine.

```bash
./bin/run_tests
./bin/run_check_procedures
```

## If `make dev_install` cannot find the `silk` package

`setup.py` installs the package `silk` from the `silk` entry at the repository root, which Git tracks as a symbolic link to the `lib` directory. Installation stops with `package directory 'silk' does not exist` when `silk` is missing or is a link to a directory that does not exist, and with `supposed package directory 'silk' exists, but is not a directory` when `silk` exists but is not a directory, for example a plain file. These read-only checks, run from the repository root, show what was checked out:

```bash
git ls-files -s silk  # mode 120000: Git tracks silk as a symbolic link
python -c "import os; print(os.readlink('silk') if os.path.islink('silk') else 'not a link', os.path.isdir('silk'))"
```

With a working link, the second command prints `lib True`. If `silk` is missing, is a link to a directory that does not exist, or is a plain file containing the text `lib` (Git checks symbolic links out that way when `core.symlinks` is `false`, such as on file systems without symbolic links), clone the repository again in a location where Git can create symbolic links.
