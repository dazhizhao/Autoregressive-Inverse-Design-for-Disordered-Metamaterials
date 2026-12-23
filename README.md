<div align="center">

  <h1 align="center">Autoregressive Inverse Design of Disordered Metamaterials for Target Nonlinear Response</h1>

  <p align="center">
    Dazhi Zhao<sup>1</sup>, Yujie Xiang<sup>1</sup>, Peng Zhang<sup>1</sup>, Ning Liu<sup>1</sup>, Xianqiao Wang<sup>2</sup>, Keke Tang<sup>1,3*</sup> </br>
<sup>1</sup><em>School of Aerospace Engineering and Applied Mechanics, Tongji University, Shanghai 200092, China</em> </br>
<sup>2</sup><em>School of ECAM, College of Engineering, University of Georgia, Athens, GA 30602, USA</em> </br>
<sup>3</sup><em>Key Laboratory of AI-aided Airworthiness of Civil Aircraft Structures, Civil Aviation Administration of China, Tongji University, Shanghai 200092, China</em> </br>
<sup>*</sup>Corresponding author: <a href="mailto:kktang@tongji.edu.cn">kktang@tongji.edu.cn</a> (Keke Tang)

  </p>
</div>


[Thin-Walled Structures 225 (2026), 114793](https://doi.org/10.1016/j.tws.2026.114793)

## Abstract

![Inverse design and forward prediction][product-screenshot]

The pursuit of novel mechanical metamaterials faces a core dilemma: while introducing architectural disorder unlocks unprecedented design space, it jeopardizes the structural connectivity essential for mechanical integrity. We introduce a data-driven framework to resolve this critical trade-off in programming nonlinear responses. Our approach pairs a generative autoregressive model for inverse design with a surrogate model for rapid forward prediction. The autoregressive model learns implicit connectivity rules from data to sequentially build valid structures targeting specific performances. We demonstrate that this method successfully designs disordered metamaterials with target nonlinear properties on demand. Analysis of the model's internal mechanism reveals its learned strategies for maintaining connectivity, highlighting a critical yet controllable trade-off between performance and connectivity. The framework exhibits strong interpolation and extrapolation capabilities, generating novel designs that outperform those in the training set. By providing a powerful and generalizable design tool, this work establishes a pathway to reliably meet complex functional requirements with disordered metamaterials, moving them from conceptual appeal toward practical viability.  </br>
**Keywords:**  Data-Driven Design, Disordered Metamaterials, Structural Connectivity, Autoregressive Model, Inverse Design, Nonlinear Response 



## Environment Setup

Run the installation commands in a Python environment with PyTorch support.

```sh
git clone https://github.com/dazhizhao/Autoregressive-Inverse-Design-for-Disordered-Metamaterials.git
cd Autoregressive-Inverse-Design-for-Disordered-Metamaterials
python -m pip install -r requirements.txt tensorboard
```

## Dataset & Checkpoints

Download the data and checkpoints from [Google Drive](https://drive.google.com/drive/folders/1lua95cX5zexfpzs-K3D9ZcxsPZSpGtCx?usp=drive_link).
The models pair structures in `ind_mat_all.mat` with response curves in `sum.xlsx`.
The inverse and forward models use `inverse_split.json` and `new_forward_split.json`, respectively.

The scripts assume an OpenBayes workspace at `/openbayes/home`.
For local use, update the absolute paths in `configs/config.yaml` and the scripts you run.
Set the data, checkpoint and output paths consistently. Both visualization scripts use `imgList.mat`.

## Usage

Start each command block in the repository root.

### Autoregressive Transformer Model for Inverse Design

The animation shows how the model selects unit cells in sequence.

![Autoregressive generation][ar]

#### Training Stage
To train the autoregressive transformer model, run this code:
```sh
  cd inverse
  python inverse.py
  ```
#### Inference Stage
The paper configuration uses 512-dimensional embeddings. For a 256-dimensional checkpoint, set `n_embd: 256` before loading it.

For disordered structures, generate the six temperature files that the forward model reads by default.
Replace `path_to_the_weight` with the AR checkpoint path.

```sh
cd inverse
for t in 0.25 0.5 0.75 1.0 1.25 1.5; do
  python post_process.py --ckpt_path path_to_the_weight --top_p 0.95 --temperature "$t"
done
```

For periodic structures, supply the target curves in `base.xlsx` and the reference structures in `base.mat`.

```sh
cd inverse
python post_process_base.py --ckpt_path path_to_the_weight --top_p 0.95 --temperature 1.0
```

### Fourier Neural Operator for Forward Prediction
#### Training Stage
To train the forward Fourier Neural Operator, run this code:
```sh
  cd forward
  python train_fno.py
  ```
#### Inference Stage
The default script reads six MAT files with 200 disordered designs each.
Each file must contain `generated_indices` and the corresponding `job_ids`.
Regenerate older files that lack IDs with `post_process.py` to preserve the pairing between targets and predictions.

Set `FNO_CHECKPOINT_DIR` to the directory containing the `best-*.ckpt` file.
Create the output directory specified by `OUTPUT_EXCEL_PATH` before running inference.

```sh
  cd forward
  python inference.py
  ```
## Citation
Please cite the paper if you use these models or data.

```bibtex
@article{zhao2026ardisorder,
  title={Autoregressive Inverse Design of Disordered Metamaterials for Target Nonlinear Response},
  author={Zhao, Dazhi and Xiang, Yujie and Zhang, Peng and Liu, Ning and Wang, Xianqiao and Tang, Keke},
  journal={Thin-Walled Structures},
  volume={225},
  pages={114793},
  doi={10.1016/j.tws.2026.114793},
  year={2026}
}
```
## Computing Resource Report
We trained and evaluated both models on a single NVIDIA RTX 4090 GPU (24 GB) on [OpenBayes](https://openbayes.com/).

## License
This project is licensed under the MIT License, see the LICENSE file for details.

[product-screenshot]: images/fig1_v2.png
[ar]: images/video.gif
