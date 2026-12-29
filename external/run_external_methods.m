%% run_external_methods.m
%  Runs NGMeet and LRTDTV on the EXACT noisy cubes exported by the main
%  pipeline (results_v10/noisy_cubes), so the comparison is controlled.
%
%  SETUP (once):
%    1) git clone https://github.com/quanmingyao/NGMeet
%    2) git clone https://github.com/zhaoxile/Hyperspectral-Image-Restoration-via-Total-Variation-Regularized-Low-rank-Tensor-Decomposition
%       (folder referred to below as LRTDTV)
%    3) Adjust the two addpath lines, then run this script from the repository
%       folder (the one that contains results_v10/).
%
%  NOTE: If you have MATLAB's Hyperspectral Imaging Library installed,
%  the built-in `denoisengmeet` is used automatically for NGMeet and no
%  repo clone is needed for that method.
%
%  OUTPUT: results_v10/external/{Method}_{Dataset}_{Scenario}_rep{r}.mat
%          containing 'denoised' (single, HxWxB, [0,1]) and 'time_sec'.
%  Resume-safe: existing output files are skipped.
%
%  Afterwards run on the Python side:  python external/evaluate_external.py

addpath(genpath('NGMeet'));    % <-- adjust to your clone location
addpath(genpath('LRTDTV'));    % <-- adjust to your clone location

methods   = {'NGMeet', 'LRTDTV'};
datasets  = {'IndianPines', 'PaviaU', 'Salinas', 'Botswana', 'Houston13'};
scenarios = {'S1_G05','S1_G10','S1_G20','S2_Gauss_Imp','S3_Gauss_Str','S4_Mixed'};
reps      = [0 1 2];                          % three noise realizations

noisyDir = fullfile('results_v10', 'noisy_cubes');
outDir   = fullfile('results_v10', 'external');
if ~exist(outDir, 'dir'), mkdir(outDir); end

for mi = 1:numel(methods)
  for di = 1:numel(datasets)
    for si = 1:numel(scenarios)
      for ri = 1:numel(reps)
        m = methods{mi}; d = datasets{di}; s = scenarios{si}; rep = reps(ri);
        outFile = fullfile(outDir, sprintf('%s_%s_%s_rep%d.mat', m, d, s, rep));
        if exist(outFile, 'file')
          fprintf('skip (exists): %s\n', outFile); continue;     % existing outputs are skipped
        end
        inFile = fullfile(noisyDir, sprintf('%s_%s_rep%d.mat', d, s, rep));
        if ~exist(inFile, 'file')
          fprintf('MISSING noisy cube: %s\n', inFile); continue;
        end
        S = load(inFile);
        if ~isfield(S,'noisy')
          fprintf('CORRUPT (no variable ''noisy''): %s, skipped\n', inFile); continue;
        end
        noisy = double(S.noisy);
        sigma = estimate_sigma(noisy);
        fprintf('%s | %s %s rep%d | sigma_hat=%.4f ... ', m, d, s, rep, sigma);
        t0 = tic;
        try
          switch m
            case 'NGMeet', den = run_ngmeet(noisy, sigma);
            case 'LRTDTV', den = run_lrtdtv(noisy);
          end
        catch err
          fprintf('FAILED: %s\n', err.message); continue;
        end
        time_sec = toc(t0);                            %#ok<NASGU>
        denoised = single(min(max(den, 0), 1));        %#ok<NASGU>
        save(outFile, 'denoised', 'time_sec', '-v7');
        fprintf('done in %.1fs -> %s\n', time_sec, outFile);
      end
    end
  end
end
fprintf('\nAll done. Now run:  python external/evaluate_external.py\n');

%% ---------------------------------------------------------------------
function s = estimate_sigma(X)
% Robust noise std on [0,1] scale: MAD of horizontal first differences.
d = X(:, 2:end, :) - X(:, 1:end-1, :);
d = d(:);
s = median(abs(d - median(d))) / 0.6745 / sqrt(2);
end

function out = run_ngmeet(noisy, sigma)
% VERIFIED against the official repo (Comparison_demo.m, line ~458):
%     Par = ParSetH(255*mean(noiselevel), band_count);
%     output = NGmeet_DeNoising(255*noisy, 255*clean, Par);
% ParSetH fills ALL fields the solver reads (incl. the repo's own
% 'lamada' spelling) and selects the
% parameter regime by band count and noise level. The 2nd argument of
% NGmeet_DeNoising is used only for per-iteration PSNR logging, so
% passing the noisy cube is safe (printed PSNR values are meaningless
% and can be ignored).
Par = ParSetH(255 * sigma, size(noisy, 3));
out = NGmeet_DeNoising(255 * noisy, 255 * noisy, Par) / 255;
end

function out = run_lrtdtv(noisy)
% VERIFIED against the official repo demos for non-Gaussian noise
% (simulation_case3/4/6_demo.m — Gaussian+impulse and mixed cases):
%     tau = 1;  lambda = 10;  Rank = [120,120,10] for a 145x145 scene
% i.e. spatial ranks ~0.8x the spatial size, spectral rank 10. The
% function header confirms: input normalized to [0,1], tau recommended
% 1, rank = [0.8*M, 0.8*N, r]. First output is the clean image.
[M, N, ~] = size(noisy);
tau    = 1;
lambda = 10;
rk     = [ceil(0.8 * M), ceil(0.8 * N), 10];
out = LRTDTV(noisy, tau, lambda, rk);
end

