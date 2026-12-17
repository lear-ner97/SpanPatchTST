# 🔬 Official Code of 
[**"SpanPatchTST: A self-supervised learning framework for short- and mid-term forecasting of power transformer load and oil temperature"**](https://doi.org/10.1016/j.segan.2026.102377)  
Published in *Sustainable Energy, Grids and Networks, 2026*


## step-by-step guidelines to reproduce the results

## install dependencies
put all the github repo in a single folder and install the packages listed in the main file ssl.py, lines 18-45

## Reproducibility of the results
In ssl.py, you should keep the following hyperparameters with the same values as in the code: <br>
seq_len=96, d_model=128, n_heads=16, n_layers=2, weight_decay=0.05, K=32.<br>
Note: hidden_lstm, layer_lstm, and dropout_lstm have no influence on our model (our model does not contain any lstm layer). They were used when we tried to see the effect of adding an lstm encoder. 

<br>

The remaining hyperparameters (lines 70-95 in ssl.py) whose values are changed throughout the expriments are the following (**refer to Table 1 in the paper to check the exact values for each experiment**):<br>
*patch_len: each input time series of length 96 is divided into patches, where the patch size = patch_len.
*d_ff: the number of neurons in the FeedForward Network (FFN).<br>
*dropout: the dropout probability of the dropout function to apply on the input embedding result.<br>
*lr: learning rate. <br>
*batch size: batch size. <br>
*mask_ratio: the proportion of patches in the input series to be masked during pretraining. <br>
*attn_dropout: the dropout probability of the dropout function to apply on the attention weights. <br>
*act: activation function in the FFN. <br>
*pre_norm: a boolean variable that indicates whether to apply pre-normalization in the transformer encoder.<br>
*overlap_ratio: the inverse of overlap_ratio represents the proportion of an input patch to be overlapping with an adjacent patch during fine-tuning. <br>
*pt_epoch: the number of pretraining epochs.<br>
*ft_epoch: the number of finetuning epochs. <br>
*pred_len: the prediction length. <br>
*dn: the dataset. Four datasets are used in our paper 'etth1', 'etth2', 'ettm1', and 'ettm2'. For more information about these datasets, you can refer to the [Informer paper's Github repository](https://github.com/zhouhaoyi/Informer2020).<br>

## Training and expected result
Once you set the hyperparameters' values please run ssl.py. You will see the evolution of the pretraining loss (train vs validation), finetuning loss (train vs validation). Finally, you will get the following:<br>
*Test MSE, Test MAE. <br>
*The weights of the best performing model will be saved in 'best_config_predlen_{pred_len}_{dn}.txt'.<br>
*The visualization of test actual data vs prediction will be displayed and saved as '{dn}_PRED_LEN_{pred_len}.png'.<br>
*Execution time. <br>

## Hyperparameter values for the supervised model
The supervised.py is run similarly to ssl.py <br>
*Etth1 <br>
overlap_ratio=2, FT_EPOCHS=30 <br>
Etth1,96: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 128, 'dropout': 0.3, 'lr': 0.001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'glu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.410118, MAE: 0.415940 <br>
Etth1,192:  {'seq_len': 96, 'patch_len': 16, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 128, 'dropout': 0.3, 'lr': 0.001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.456468, MAE: 0.438087 <br>
Etth1,336:  {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 128, 'dropout': 0.3, 'lr': 0.001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'glu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.482462, MAE: 0.457732 <br>
Etth1, 720:  {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 128, 'dropout': 0.3, 'lr': 0.001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'glu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.565161, MAE: 0.519746 <br>
Etth1 avg: mse 0.4785 , mae 0.4578 <br>
<br>
*Etth2 <br>
overlap_ratio=2, FT_EPOCHS=30  <br>
Etth2,96: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 128, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'glu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.287266, MAE: 0.341535 <br>
Etth2, 192: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 128, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'glu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.365723, MAE: 0.398220 <br>
Etth2, 336: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 128, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'glu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.393114, MAE: 0.424888 <br>
Etth2, 720: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 128, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'glu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.427908, MAE: 0.446069 <br>
Etth2 avg:  mse 0.3685, mae: 0.4026 <br>

*Ettm2 <br>
overlap_ratio=2, FT_EPOCHS=20  <br>
Ettm2,96: {'seq_len': 96, 'patch_len': 16, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 256, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.176082, MAE: 0.258839 <br>
Ettm2,192: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 256, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.243887, MAE: 0.301891 <br>
Ettm2, 336: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 256, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.305886, MAE: 0.342940 <br>
Ettm2, 720: {'seq_len': 96, 'patch_len': 16, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 256, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.401909, MAE: 0.401848 <br>
Ettm2 avg: mse 0.2819, mae 0.3263 <br>

*Ettm1 <br>
overlap_ratio=2, FT_EPOCHS=20 <br>
Ettm1,96: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 256, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.328322, MAE: 0.369410 <br>
Ettm1,192: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 256, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.365206, MAE: 0.385820 <br>
Ettm1,336: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 256, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.395741, MAE: 0.407039 <br>
Ettm1,720: {'seq_len': 96, 'patch_len': 12, 'd_model': 128, 'n_heads': 16, 'n_layers': 2, 'd_ff': 256, 'dropout': 0.3, 'lr': 0.0001, 'batch_size': 64, 'mask_ratio': 0.3, 'weight_decay': 0.05, 'K': 32, 'attn_dropout': 0.4, 'act': 'gelu', 'pre_norm': True, 'hidden_lstm': 128, 'layer_lstm': 3, 'dropout_lstm': 0.4} <br>
Test MSE: 0.450898, MAE: 0.437003 <br>
Ettm1 avg: mse 0.385, mae 0.3998 <br>

## Acknowledgement
Through our work, we tried to improve the results of the paper [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730). We truly appreciate the authors' [Github repository](https://github.com/yuqinie98/PatchTST?tab=readme-ov-file) for the valuable code base. <br>

## 📬 Contact
If you have questions or encounter issues, please [open an issue](https://github.com/lear-ner97/SpanPatchTST/issues) or send an email to sami.benbrahim@mail.concordia.ca.

## 📖 Citation

If you use this code or find our work helpful, please consider citing:

```bibtex
@article{BENBRAHIM2026102377,
title = {SpanPatchTST: A self-supervised learning framework for short- and mid-term forecasting of power transformer load and oil temperature},
journal = {Sustainable Energy, Grids and Networks},
volume = {47},
pages = {102377},
year = {2026},
issn = {2352-4677},
doi = {https://doi.org/10.1016/j.segan.2026.102377},
url = {https://www.sciencedirect.com/science/article/pii/S2352467726002596},
author = {Sami {Ben Brahim} and Manar Amayri and Nizar Bouguila}
}

