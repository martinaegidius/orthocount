# orthocount

End-to-end geospatial computer vision pipeline for counting festival tents and pavilions from aerial orthophotos.

## Installation 
Create an environment. 
Run `pip install -e .`

This install requirements.txt and orthocount as a package. 

In addition, install the fitting version of torch for your computer, e.g.:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`

If you want to make small adaptations of the code only, reinstall the changed modules using: 
`pip install -e . --no-deps`

## Running 
The pipeline can be run as-is for inference on your own pavillion dataset, or can be used for preprocessing, training a model for another goal, and analysis. 

#### GDAL Preprocessing 
Add your data to the *data/* folder, and adapt the *gdal_preprocessing* and *storage* configs accordingly. The main configuration is *config.yaml*. Use this as a point of reference for getting started. E.g. assume you have a geotiff dataset for 2026: 
1. Create a folder and place the dataset in *data/2026/input_resolution/geotiff/yourgeo.tiff*
2. Change the **year** and **src_geotiff_filename** in the preprocessing-configuration you use to point to the new file 
3. Ensure that *config.yaml* points to the storage option you use. For external storage, use the *storage/hdd.yaml* configuration, and create a path for the dataset here. 

Now run: 
``python
python3 -m src.orthocount.data.preprocess
``

The output will be created in *data* as according to gdal_preprocessing config of choice. 



## TODO 

- Update requirements.txt 
- Add __init__.py files everywhere..

## Project structure

The directory structure of the project looks like this:
```txt
├── .github/                  # Github actions and dependabot
│   ├── dependabot.yaml
│   └── workflows/
│       └── tests.yaml
├── configs/                  # Configuration files
├── data/                     # Data directory
│   ├── processed
│   └── raw
├── dockerfiles/              # Dockerfiles
│   ├── api.Dockerfile
│   └── train.Dockerfile
├── docs/                     # Documentation
│   ├── mkdocs.yml
│   └── source/
│       └── index.md
├── models/                   # Trained models
├── notebooks/                # Jupyter notebooks
├── reports/                  # Reports
│   └── figures/
├── src/                      # Source code
│   ├── project_name/
│   │   ├── __init__.py
│   │   ├── api.py
│   │   ├── data.py
│   │   ├── evaluate.py
│   │   ├── models.py
│   │   ├── train.py
│   │   └── visualize.py
└── tests/                    # Tests
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_data.py
│   └── test_model.py
├── .gitignore
├── .pre-commit-config.yaml
├── LICENSE
├── pyproject.toml            # Python project file
├── README.md                 # Project README
├── requirements.txt          # Project requirements
├── requirements_dev.txt      # Development requirements
└── tasks.py                  # Project tasks
```


Created using [mlops_template](https://github.com/SkafteNicki/mlops_template),
a [cookiecutter template](https://github.com/cookiecutter/cookiecutter) for getting
started with Machine Learning Operations (MLOps).

## Decision logs 

### Resolution
We tune the canonical pixel resolution to support potential downstream tent-detection. As a result, we use the following [table values](https://www.harald-nyborg.dk/harald-nyborg-festivaltelt-2-personer) for the smallest commonly occuring festival tent: 
Width: 1,4 m
Length: 2,05 m

In order to safely be able to detect this size, we will want it to be at least 20 pixels in the shortest dimension. As a result we need $140cm/20pixels = 7 cm/pixel$ resolution. In order to allow potential other users to use the models, the target resolution thus is chosen as 10 cm per pixel unless this proves impractical. 

We assume white pavillions to be the common harald nyborg 3x3 pavillion: 
https://www.harald-nyborg.dk/pavillon-3-x-3-meter-hvid?qwerty=Cj0KCQjwkOvTBhDgARIsAKUNyRuHnUk1V0mioF32qBSkxz2GonGyDYgHOWZOe4IGIFyicT4kmbwPzNMaAgEbEALw_wcB&gad_source=1&gad_campaignid=22306451493&gclid=Cj0KCQjwkOvTBhDgARIsAKUNyRuHnUk1V0mioF32qBSkxz2GonGyDYgHOWZOe4IGIFyicT4kmbwPzNMaAgEbEALw_wcB

with side dimensions 3m x 3m

# Usage 
Start by annotating your dataset using QGIS or similar. 
Install orthocount locally in a virtual environment using 
```
pip -m install -r requirements.txt
pip -m install .
```
 

#### Preprocessing (gdal transformations and tiling)
The dataset is cropped (to the ROI) and downsampled using gdal (preprocessing configs). Followingly, it is tiled using the tiling configuration. To run the preprocessing pipeline, change the configs and then run:
`python3 -m src.orthocount.data.preprocess`


#### Annotation file 
Create a annotations folder in your dataset year, i.e. data/<insert_year>/annotations. 
This should be populated with a CVAT dataset instance. 
To do so, create a CVAT dataset for your tiled data. 
It can be created without labels if you only want to do inference. 
After creating/annotating the dataset, export it from CVAT in COCO 1.0 format. 
Save as *data/<insert_year>/annotations/instances_default.json*.

###### Using pre-annotated data
When initially creating the task dataset, set the sorting order as Random, and in addition provide a segment size in the advanced configuration. This allows you to not have to refine all annotations, but only a random subset. Doing it in this way will allow CVAT to handle your refinement progress. 

Create your task dataset, and navigate to the tasks pane. Press open on your given dataset. Press "Actions" in the upper right corner, and choose "Upload annotations". This allows you to use the model checkpoints from last year for creating a coarse annotated dataset which can be refined quicker than labelling from the bottom. In addition, this can be used for labelling in an active learning framework - i.e. ensuring that you only spend time on hard samples for the model. An active learning sample selector is not implemented in the current version.  

#### Inference
Run the inference pipeline using 
`python3 -m src.orthocount.predict.predict`

The prediction pipeline works as follows: 
1. Normalize image
2. Predict using pre-trained network
4. Postprocess prediction (confidence filtering, area filtering, and within tile NMS using an iou threshold)
5. (Optional): Visualize predictions (if __visualize_predictions__ is true in *prediction.yaml*)
6. Transform and merge predictions in the geographical coordinate system
7. NMS in the geographical coordinate system (i.e. spanning across tile boundaries)
8. (Optional): Export predictions in CVAT COCO format for model-assisted annotation (if __cvat_preannotation__ is true in *prediction.yaml*) 

#### Training a model
Run the training pipeline using 
`python3 -m src.orthocount.training.train`

And configure the __training/baseoptimizer.yaml__ config.

Relevant configuration files: 
- prediction/prediction.yaml (inference settings and filtering)
- evaluation/evaluate.yaml (whether to evaluate on training samples and whether to visualize predictions in tandem with ground truth annotations. Very easy to expand to a validation set if you desire)

# Log for self: 
- [x] 07/12/2026: Clean up minor bugs. Create CVAT dset for 2026. Run inference for 2026 -> exported COCO annotations. Changed train.py to support training from checkpoint (still need to check it works after annotation)
- [x] 08/12/2026: Re-annotate 2026 using pseudolabels. Build support for from_checkpoint retraining, ensuring you do not overwrite the current 2025 model. 
- [x] 09/12/2026: Finish annotation. 
- [ ] 10/12/2026: Refactor analysis pipeline to match what the team wants - camping types have been added. 

# TODOs: 
- [ ] automatically construct the instances_default.json during preprocessing to allow for faster inference for non-training datasets. It is a waste of time to have to configure cvat just for generating a json for these cases. Of course, allow overriding using CVAT for training cases.  
- [ ] Make an augmentation config. Currently hard-coded. Is ugly and unclear for reader. 
- [ ] Seperate optimizer and model config. Should be seperate for cleaniness.
- [ ] Active learning sample selector?
