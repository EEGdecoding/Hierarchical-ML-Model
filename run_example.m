%% Code-only example: create a new synthetic cohort and run native MATLAB LOSO.
% MATLAB R2023b + Statistics and Machine Learning Toolbox.
% No real feature arrays or fitted models are shipped with this repository.
clear;clc;
here=fileparts(mfilename('fullpath'));addpath(fullfile(here,'src'));
[R,C]=make_synthetic_example(10,731021);
cfg=struct('verbose',true,'classify',true);
OUT=train_hierarchical_model(R,C,cfg);
fprintf('SYNTHETIC ONLY: n=%d, OOF r=%.4f, R2=%.4f, MAE=%.4f\n',...
 numel(OUT.y_true),OUT.r,OUT.R2,OUT.MAE);
fprintf('Same-inner Youden balanced accuracy=%.4f\n',OUT.classification.balanced_accuracy);
% Full native permutation reference (slow):
% P=full_pipeline_permutation(R,C,cfg,struct('n_perm',5000,'seed',20261121));
% For the study-compatible fast permutation schedule, use the Python entry.
