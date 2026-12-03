# [TPAMI'2026] - SGLATrackV2

The official implementation for the **TPAMI 2026** paper

\[[_Learning Adaptive Two-Stream One-Stage Vision Transformers for Real-Time UAV Tracking_](https://ieeexplore.ieee.org/abstract/document/11812706/)\]


Models, Raw Results, and Training Logs are available for download at [here](https://pan.baidu.com/s/1icS1FGPzR7hhnJK7m6Sz2Q?pwd=dtbv), code: dtbv


## Training Data Preparation
Put the training datasets in ./data. It should look like:
   ```
   ${PROJECT_ROOT}
    -- data
        -- lasot
            |-- airplane
            |-- basketball
            |-- bear
            ...
        -- got10k
            |-- test
            |-- train
            |-- val
        -- coco
            |-- annotations
            |-- images
        -- trackingnet
            |-- TRAIN_0
            |-- TRAIN_1
            ...
            |-- TRAIN_11
            |-- TEST
   ```

## Test Data Preparation

For ease of testing, we have made the structured dataset available for download at [here](https://pan.baidu.com/s/1p0H_hHGUAc3fWkD3wlfNcw?pwd=e22r), code: e22r.

Put the test datasets in ./data. It should look like:
   ```
   ${PROJECT_ROOT}
    -- data
        -- UAV123
            |-- anno
            |-- data_seq
        -- UAV123_10fps
            |-- anno
            |-- data_seq
        -- uavdt
            |-- anno
            |-- sequences
        -- V4RFlight112
            |-- anno
            |-- anno_l
            |-- data_seq
            |-- attributes
        -- DTB70
            |-- Animal1
            |-- Animal2
            ...
        -- VisDrone2018-SOT-test-dev
            |-- annotations
            |-- sequences
            |-- attributes
   ```

## Set project paths
Run the following command to set paths for this project
```
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output
```
After running this command, you can also modify paths by editing these two files
```
lib/train/admin/local.py  # paths about training
lib/test/evaluation/local.py  # paths about testing
```


## Training
Download pre-trained CAEV2-Small weights [here](https://github.com/Atten4Vis/CAE/tree/master/project/CAEv2) or [here](https://pan.baidu.com/s/1icS1FGPzR7hhnJK7m6Sz2Q?pwd=dtbv) and put it under `$PROJECT_ROOT$/pretrained_networks` 

```
python tracking/train.py \
--script sglatrackv2 --config baseline_WOCE \
--save_dir ./output \
--mode multiple --nproc_per_node 4 \
--use_wandb 0
```

Replace `--config` with the desired model config under `experiments/sglatrackv2`.

We use [wandb](https://github.com/wandb/client) to record detailed training logs, in case you don't want to use wandb, set `--use_wandb 0`.


## Test and Evaluation
- UAV123 or other off-line evaluated benchmarks (modify `--dataset` correspondingly)
```
python tracking/test.py --tracker_param sglatrackv2 --dataset uav123 --threads 8 --num_gpus 4
python tracking/analysis_results.py # need to modify tracker configs and names
```
- uav123_10fps
```
python tracking/test.py  --tracker_param sglatrackv2 --dataset uav123_10fps --threads 8 --num_gpus 4
```
- uavtrack_L
```
python tracking/test.py  --tracker_param sglatrackv2 --dataset uavtrack --threads 8 --num_gpus 4
```
- uavtrack112
```
python tracking/test.py  --tracker_param sglatrackv2 --dataset uavtrack112 --threads 8 --num_gpus 4
```
- uavdt
```
python tracking/test.py  --tracker_param sglatrackv2 --dataset uavdt --threads 8 --num_gpus 4
```
- dtb70
```
python tracking/test.py  --tracker_param sglatrackv2 --dataset dtb70 --threads 8 --num_gpus 4
```
- visdrone
```
python tracking/test.py  --tracker_param sglatrackv2 --dataset visdrone --threads 8 --num_gpus 4
```

## Test FLOPs, and Speed
*Note:* The speeds reported in our paper were tested on a single RTX2080Ti GPU.

```
python tracking/profile_model.py
```


## Contact
For any questions or cooperation, please contact xcc23cg@163.com or wechat: chaocan23
