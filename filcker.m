%% SSVEP 9-17 Hz Topographic Mapping (4.5-sec trials, min-max normalized)
clear; clc; close all;

%% 1. 啟動 EEGLAB 並匯入 Dataset
if exist('eeglab', 'file') == 2 && isempty(which('pop_eegfiltnew'))
    eeglab nogui;
end

data_file = 'Acquisition1211_02chenenpy_convert.set';
data_path = 'C:\Users\M153020085\Documents\MATLAB\code\BCI_Matlab_code\final_project\SSVEP_data\';

[~, ~, ext] = fileparts(data_file);

if strcmpi(ext, '.set')
    EEG = pop_loadset('filename', data_file, 'filepath', data_path);
elseif strcmpi(ext, '.mat')
    loaded = load(fullfile(data_path, data_file));
    if isfield(loaded, 'EEG')
        EEG = loaded.EEG;
    else
        error('在 .mat 檔中找不到 EEG 結構，請改用 pop_importdata 建立 EEG。');
    end
else
    error('不支援的副檔名 %s，請修改匯入區塊。', ext);
end

%% 1-2. 若缺少電極座標，自動套用 EEGLAB 內建標準電極位置檔
if isempty(EEG.chanlocs) || ~isfield(EEG.chanlocs, 'theta') || isempty([EEG.chanlocs.theta])
    eeglab_dir = fileparts(which('eeglab'));
    
    candidate_locs = {
        fullfile(eeglab_dir, 'plugins', 'dipfit', 'standard_BEM', 'elec', 'standard_1005.elc'),
        fullfile(eeglab_dir, 'sample_locs', 'standard-10-5-cap385.elp'),
        fullfile(eeglab_dir, 'functions', 'supportfiles', 'channel_location_files', 'standard-10-5-cap385.elp')
    };
    
    loc_file = '';
    for k = 1:numel(candidate_locs)
        if exist(candidate_locs{k}, 'file') == 2
            loc_file = candidate_locs{k};
            break;
        end
    end
    
    if ~isempty(loc_file)
        EEG = pop_chanedit(EEG, 'lookup', loc_file);
    else
        EEG = pop_chanedit(EEG, 'lookup', '');
    end
    
    if isempty(EEG.chanlocs) || ~isfield(EEG.chanlocs, 'theta') || isempty([EEG.chanlocs.theta])
        disp('目前通道名稱：');
        disp({EEG.chanlocs.labels});
        error('仍無法取得有效的電極座標，請確認通道名稱是否為標準 10-20 / 10-10 命名。');
    end
end

%% 2. 連續資料階段做 8 ~ 25 Hz 帶通濾波
EEG = pop_eegfiltnew(EEG, 8, 25);

%% 3. 依 Event '11' 擷取 4.5 秒 Epoch，並依 201~209 分群（9~17 Hz）
win_sec = 4.5;
freqs = 9:17;         % 9 ~ 17 Hz
target_codes = 201:209; % 201 -> 9Hz, ..., 209 -> 17Hz
n_freqs = numel(freqs);

EEG_ep = pop_epoch(EEG, {'11'}, [0 win_sec], ...
    'newname', 'SSVEP_4p5s_topo', ...
    'epochinfo', 'yes', ...
    'verbose', 'off');

keep_idx = (EEG_ep.times >= 0) & (EEG_ep.times <= win_sec * 1000);
data_win = EEG_ep.data(:, keep_idx, :); % [n_chan x n_samples x n_trials]
[n_chan, n_samp, ~] = size(data_win);

all_types = {EEG.event.type};
all_lats  = [EEG.event.latency];
type_nums = nan(1, numel(all_types));
for k = 1:numel(all_types)
    if isnumeric(all_types{k})
        type_nums(k) = all_types{k};
    else
        val = str2double(strtrim(num2str(all_types{k})));
        if ~isnan(val)
            type_nums(k) = val;
        end
    end
end

cond_trials = cell(1, n_freqs);
start_indices = find(type_nums == 11);
n_ep = min(EEG_ep.trials, numel(start_indices));

for ep = 1:n_ep
    ev11_idx = start_indices(ep);
    ev11_lat = all_lats(ev11_idx);
    
    found_idx = [];
    for j = (ev11_idx + 1):numel(type_nums)
        dt_sec = (all_lats(j) - ev11_lat) / EEG.srate;
        if dt_sec > 8
            break;
        end
        if ismember(type_nums(j), target_codes)
            found_idx = type_nums(j) - 200; % 201->1 (9Hz), ..., 209->9 (17Hz)
            break;
        end
    end
    
    if ~isempty(found_idx) && found_idx >= 1 && found_idx <= n_freqs
        cond_trials{found_idx} = cat(3, cond_trials{found_idx}, data_win(:, :, ep));
    end
end

%% 4. 計算各閃爍條件下、各通道在 9~17 Hz 的平均振幅並跨 trials 平均
topo_raw = nan(n_freqs, n_freqs, n_chan);

nfft = max(2048, 2^nextpow2(n_samp));
f_axis = (0:(nfft-1)) * (EEG.srate / nfft);

for c_flick = 1:n_freqs
    tr_cube = cond_trials{c_flick};
    n_tr = size(tr_cube, 3);
    fprintf('閃爍頻率 %2d Hz：共 %d 個 trials\n', freqs(c_flick), n_tr);
    if n_tr == 0
        continue;
    end
    
    spec_all_tr = zeros(n_chan, nfft, n_tr);
    for r = 1:n_tr
        seg = squeeze(tr_cube(:, :, r));
        fft_mag = abs(fft(seg, nfft, 2)) / (n_samp / 2);
        spec_all_tr(:, :, r) = fft_mag;
    end
    mean_spec = mean(spec_all_tr, 3);
    
    for r_resp = 1:n_freqs
        target_f = freqs(r_resp);
        [~, f_idx] = min(abs(f_axis - target_f));
        topo_raw(r_resp, c_flick, :) = mean_spec(:, f_idx);
    end
end

%% 5. 跨所有條件與頻率做 Min-Max 正規化：(x - min) / (max - min)
valid_vals = topo_raw(~isnan(topo_raw));
min_val = min(valid_vals);
max_val = max(valid_vals);

if max_val > min_val
    topo_norm = (topo_raw - min_val) / (max_val - min_val);
else
    topo_norm = zeros(size(topo_raw));
end

%% 6. 繪製 9x9 Topographic Mapping 矩陣 + 右側整條大 Colorbar
fig = figure('Name', 'SSVEP Topographic Mapping (9-17 Hz)', ...
    'Color', 'w', ...
    'Units', 'pixels', ...
    'Position', [50, 30, 1340, 1000]);

colormap(fig, gray); % 可改為 parula、jet 或 hot

% 版面邊界與子圖間距設定（避開 tiledlayout 與 topoplot 的衝突）
margin_l = 0.06;
margin_r = 0.11;
margin_t = 0.09;
margin_b = 0.04;
gap = 0.008;

tile_w = (1 - margin_l - margin_r - (n_freqs - 1) * gap) / n_freqs;
tile_h = (1 - margin_t - margin_b - (n_freqs - 1) * gap) / n_freqs;

for r_resp = 1:n_freqs
    for c_flick = 1:n_freqs
        x_pos = margin_l + (c_flick - 1) * (tile_w + gap);
        y_pos = 1 - margin_t - r_resp * tile_h - (r_resp - 1) * gap;
        
        ax = axes('Parent', fig, 'Position', [x_pos, y_pos, tile_w, tile_h]);
        
        vals_ch = squeeze(topo_norm(r_resp, c_flick, :));
        if any(~isnan(vals_ch))
            topoplot(vals_ch, EEG.chanlocs, ...
                'maplimits', [0 1], ...
                'electrodes', 'off', ...
                'style', 'both', ...
                'conv', 'on', ...
                'verbose', 'off');
        end
        
        if r_resp == 1
            title(ax, sprintf('%d Hz', freqs(c_flick)), 'FontSize', 10, 'FontWeight', 'bold');
        end
        if c_flick == 1
            ylabel(ax, sprintf('%d Hz', freqs(r_resp)), ...
                'FontSize', 10, 'FontWeight', 'bold', 'Visible', 'on');
        end
    end
end

% 整體大標題
annotation(fig, 'textbox', [margin_l, 0.94, 1 - margin_l - margin_r, 0.05], ...
    'String', 'SSVEP Topographic Mapping (4.5-sec trials, Min-Max Normalized)', ...
    'EdgeColor', 'none', ...
    'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'middle', ...
    'FontSize', 14, ...
    'FontWeight', 'bold');

% 在最右側放置一條貫穿整高度的大 Colorbar
cb_ax = axes('Parent', fig, 'Position', [0.91, margin_b, 0.02, 1 - margin_t - margin_b], 'Visible', 'off');
caxis(cb_ax, [0 1]);
cb = colorbar(cb_ax, 'Position', [0.91, margin_b, 0.02, 1 - margin_t - margin_b]);
cb.Label.String = 'Normalized Amplitude (0–1)';
cb.Label.FontSize = 12;
cb.Label.FontWeight = 'bold';

drawnow;