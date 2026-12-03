# Variational Causal Intervention for Mirror Perception (AAAI27)

## Dataset

- [MSD (Mirror Segmentation Dataset)](https://mhaiyang.github.io/ICCV2019_MirrorNet/index): *Where Is My Mirror?* (ICCV 2019).
- [PMD (Progressive Mirror Detection)](https://jiaying.link/cvpr2020-pgd/): *Progressive Mirror Detection* (CVPR 2020).
- [VMD (Video Mirror Detection)](https://jiaying.link/cvpr2023-vmd/): *Learning to Detect Mirrors from Videos via Dual Correspondences* (CVPR 2023).

Download the datasets from their respective project pages and set the dataset paths in the training and testing scripts.

## Experimental Results

- Download the [prediction results from Google Drive](https://drive.google.com/file/d/1pGKIGI1VCuexvTQ4dShUrWe_stb1lqGe/view?usp=drive_link).

## Code

### Train

- Download the dataset and required pretrained model.
- Set the paths in the training script you use: `Train.py`, `Train_mae_MSD.py`, `Train_mae_PMD.py`, or `Train_mae_VMD.py`.
- Run the selected script with Python, for example, `python Train.py`.

### Test and Evaluate

- Set the paths and filenames in the testing and evaluation scripts.
- Run `python Testing.py` to generate predictions.
- Run `python eval.py` and `python eval_mirror.py` to evaluate the predictions.

## Contact

If you have any questions, please contact [zhamf1116@gmail.com](mailto:zhamf1116@gmail.com).
