%% Sudoku SSVEP - Multi-Channel Spatial Filtering, Latency Trimming, Harmonic-Weighted FBCCA & Soft Voting
% Integrates four training-free accuracy upgrades (base MATLAB, no Signal Processing / Stats Toolbox):
%   Strategy 1: Multi-channel occipital/parieto-occipital spatial filtering (SVD canonical correlation)
%               for CCA & FBCCA (while keeping Oz for single-channel PSD & Spectrogram figures).
%   Strategy 2: Latency/saccade trimming: discards initial 0-0.5 s gaze-shift transient, analyzing
%               steady-state [0.5, 4.5] s (four phase-aligned 1-s sub-trials: 0.5-1.5, 1.5-2.5, 2.5-3.5, 3.5-4.5 s).
%   Strategy 3: Harmonic-separated weighted CCA/FBCCA (up to 4 harmonics <= 42 Hz across 4 subbands)
%               to eliminate 8 Hz vs 16 Hz 2nd-harmonic subspace aliasing and capture square-wave 3f energy.
%   Strategy 4: Within-trial Z-score normalized Soft Score Fusion across the 3 conditions.
clear; clc; close all;

%% 1. Load the preprocessed EEGLAB SET file (0-4.5 s epoch covering steady-state 0.5-4.5 s)
if exist('pop_loadset','file') ~= 2
    eeglab;
end
[file, path] = uigetfile('*.set', 'Select Sudoku_SSVEP_preprocessed.set');
if isequal(file,0), return; end
EEG = pop_loadset('filename',file,'filepath',path);
EEG = eeg_checkset(EEG);
Fs = EEG.srate;
chanLabels = {EEG.chanlocs.labels};
freq = [16 9 10 11 12 13 14 15 8];
fullWindow = [0 4.5];        % Raw epoch span from Event 11 (compatible with preprocessed SET)
latencyOffsetSec = 0.5;      % Strategy 2: trim initial 0.5 s gaze-saccade & visual latency
subTrialSec = 1;             % 1 second per steady-state sub-trial
numSubTrials = 4;            % 4 steady-state 1-s sub-trials in [0.5, 4.5] s
steadyWindow = [latencyOffsetSec, latencyOffsetSec + numSubTrials*subTrialSec]; % [0.5 4.5] s
answerCodes = 201:209;       % Digit 1..9 hardware answer codes
artifactLimitUV = 100;       % Oz peak absolute amplitude limit (uV)

assert(steadyWindow(2)<=fullWindow(2)+1e-9, ...
    'Steady-state window exceeds full extraction window.');
assert(numel(answerCodes)==9 && numel(unique(answerCodes))==9, ...
    'answerCodes must contain nine distinct verified hardware codes.');
assert(isscalar(artifactLimitUV) && artifactLimitUV>0, ...
    'artifactLimitUV must be positive.');

% Use the labels stored by Sudoku_SSVEP_Preprocessing_4p5sec.m.
if isfield(EEG,'etc') && isfield(EEG.etc,'sudoku') && ...
        isfield(EEG.etc.sudoku,'labels')
    info = EEG.etc.sudoku;
    if isfield(info,'freq'), freq = double(info.freq(:))'; end
    labels = info.labels;
    Y = double(labels.AnswerNum(:));
    answerEvent = 200+Y;

    % Verify that unique onset trial IDs agree with the stored label order.
    if ismember('Trial',labels.Properties.VariableNames) && isfield(EEG.event,'epoch')
        ids = nan(EEG.trials,1);
        for e = 1:numel(EEG.event)
            m = regexp(char(string(EEG.event(e).type)), ...
                '^SSVEP_T(\d+)$','tokens','once');
            if ~isempty(m)
                ids(EEG.event(e).epoch) = str2double(m{1});
            end
        end
        if any(isfinite(ids))
            assert(isequal(ids,double(labels.Trial(:))), ...
                'SET epoch order differs from saved labels. Re-run preprocessing.');
        end
    end

    % Accept existing [0 4.5] preprocessed SET files (or any window covering [0.5 4.5] s).
    assert(isfield(info,'analysisWindow') && numel(info.analysisWindow)==2 && ...
        double(info.analysisWindow(1))<=steadyWindow(1) && ...
        double(info.analysisWindow(2))>=steadyWindow(2), ...
        'Re-run Sudoku_SSVEP_Preprocessing_4p5sec.m on continuous EEG first.');

    subLen = round(subTrialSec*Fs);
    steadyLen = numSubTrials*subLen;
    i0 = round((steadyWindow(1)-EEG.xmin)*Fs)+1;
    idx = i0:(i0+steadyLen-1);
    assert(idx(1)>=1 && idx(end)<=EEG.pnts, ...
        'The SET epochs do not contain the 0.5-4.5 s steady-state window.');
    X = EEG.data(:,idx,:); % nbchan x steadyLen (0.5-4.5 s) x numOnsetTrials
else
    % Fallback for ORIGINAL CONTINUOUS SET files with hardware events.
    if EEG.trials ~= 1 || ~isempty(EEG.epoch)
        error(['Epoched SET has no sudoku labels. Use the SET exported by ', ...
            'Sudoku_SSVEP_Preprocessing_4p5sec.m or the original continuous SET.']);
    end
    assert(~isempty(EEG.event),'No events in SET.');
    assert(Fs>90,'Sampling rate too low for 1-45 Hz filter.');
    EEG = pop_eegfiltnew(EEG,1,[]);
    EEG = pop_eegfiltnew(EEG,[],45);
    if EEG.srate>250, EEG = pop_resample(EEG,250); end
    EEG = eeg_checkset(EEG);
    Fs = EEG.srate;
    chanLabels = {EEG.chanlocs.labels};

    [lat,ord] = sort(double([EEG.event.latency]));
    lat = lat(:)';
    ord = ord(:)';
    types = arrayfun(@(e) strtrim(char(string(e.type))), ...
        EEG.event(ord),'UniformOutput',false);
    types = reshape(types,1,[]);
    codes = str2double(types);
    for e = 1:numel(types)
        m = regexp(types{e},'^[Ss]\s*(\d+)$','tokens','once');
        if ~isempty(m), codes(e) = str2double(m{1}); end
    end
    boundary = strcmpi(types,'boundary') | codes==-99;
    starts = find(codes==11);
    subLen = round(subTrialSec*Fs);
    steadyLen = numSubTrials*subLen;
    fullLen = round(diff(fullWindow)*Fs);
    offsetSamples = round((steadyWindow(1)-fullWindow(1))*Fs);
    X = zeros(EEG.nbchan,steadyLen,0,'single');
    Y = zeros(0,1);
    answerEvent = zeros(0,1);

    oz = find(strcmpi(strtrim(string(chanLabels)),"Oz"),1);
    assert(~isempty(oz),'Oz channel not found. Check chanLabels.');

    eventLog = table((1:numel(lat))',string(types(:)),codes(:), ...
        (lat(:)-1)/Fs,'VariableNames',{'EventIndex','Type','Code','Time_s'});
    disp(eventLog);
    fprintf('Event 10: %d | Event 11: %d | Event 20: %d | Answer events: %d\n', ...
        nnz(codes==10),numel(starts),nnz(codes==20),nnz(ismember(codes,answerCodes)));

    nStart = numel(starts);
    reason = repmat("Not processed",nStart,1);
    startTime = reshape((lat(starts)-1)/Fs,[],1);
    cueDuration = nan(nStart,1);
    stimDuration = nan(nStart,1);
    peakOz = nan(nStart,1);
    actualCode = nan(nStart,1);
    for j = 1:nStart
        a = starts(j);
        nextTrial = find((codes==10 | codes==11) & (1:numel(codes))>a,1,'first');
        if isempty(nextTrial), nextTrial = numel(codes)+1; end
        trialEvents = a+1:nextTrial-1;

        p = find(codes(1:a-1)==10 | codes(1:a-1)==11,1,'last');
        if ~isempty(p) && codes(p)==10
            cueDuration(j) = (lat(a)-lat(p))/Fs;
        end

        b = trialEvents(find(codes(trialEvents)==20,1,'first'));
        if isempty(b)
            reason(j) = "Missing Event 20 before next trial";
            continue;
        end
        stimDuration(j) = (lat(b)-lat(a))/Fs;
        afterEnd = b+1:nextTrial-1;
        answers = afterEnd(ismember(codes(afterEnd),answerCodes));
        if isempty(answers)
            reason(j) = "Missing answer event after Event 20";
            continue;
        end
        if numel(unique(codes(answers)))~=1
            reason(j) = "Ambiguous answer events";
            continue;
        end
        c = answers(1);
        actualCode(j) = codes(c);
        if any(boundary(a:c))
            reason(j) = "Boundary within trial";
            continue;
        end

        % Keep identical 0-4.5 s validity check so retained trial count matches baseline.
        i0Full = round(lat(a)+fullWindow(1)*Fs);
        idxFull = i0Full:(i0Full+fullLen-1);
        if idxFull(1)<1 || idxFull(end)>EEG.pnts || idxFull(end)>=lat(b)
            reason(j) = "Incomplete 4.5 s stimulation window";
            continue;
        end
        dFull = double(EEG.data(:,idxFull));
        xOzFull = dFull(oz,:);
        if any(~isfinite(xOzFull))
            reason(j) = "Non-finite Oz data";
            continue;
        end
        peakOz(j) = max(abs(xOzFull));
        if peakOz(j)>artifactLimitUV
            reason(j) = "Oz artifact above threshold";
            continue;
        end
        dSteady = dFull(:,(offsetSamples+1):(offsetSamples+steadyLen));
        xOzSteady = dSteady(oz,:);
        xOzSubs = reshape(xOzSteady,subLen,numSubTrials);
        if norm(xOzSteady-mean(xOzSteady))==0 || ...
                any(sqrt(sum((xOzSubs-mean(xOzSubs,1)).^2,1))==0)
            reason(j) = "Flat Oz signal";
            continue;
        end
        X(:,:,end+1) = single(dSteady);
        Y(end+1,1) = find(answerCodes==codes(c),1);
        answerEvent(end+1,1) = codes(c);
        reason(j) = "Retained";
    end

    trialLog = table((1:nStart)',startTime,cueDuration,stimDuration, ...
        actualCode,peakOz,reason,'VariableNames', ...
        {'OnsetTrial','Start_s','Cue_s','Stimulus_s','AnswerEvent','OzPeak_uV','Status'});
    disp(trialLog);
    logDir = fullfile(path,'SSVEP_Oz_NoToolbox');
    if ~isfolder(logDir), mkdir(logDir); end
    writetable(eventLog,fullfile(logDir,'Event_Diagnostics.csv'));
    writetable(trialLog,fullfile(logDir,'Trial_Diagnostics.csv'));
    fprintf('Continuous SET: retained %d / %d onset events.\n',numel(Y),nStart);
    if isempty(Y)
        error(['No valid trials. Check Event_Diagnostics.csv and Trial_Diagnostics.csv ', ...
            'in %s. Do not assign predicted digits as ground truth.'],logDir);
    end
end

Y = Y(:);
numOnsetTrials = numel(Y);
assert(~isempty(Y) && size(X,3)==numOnsetTrials && all(ismember(Y,1:9)), ...
    'EEG trial count and answer labels do not match.');
assert(size(X,2)==numSubTrials*subLen && abs(subLen/Fs - subTrialSec)<1e-6, ...
    'Sampling rate must yield an exact integer number of samples per 1-s sub-trial.');
assert(numel(freq)==9 && all(isfinite(freq)) && all(freq>0) && ...
    numel(unique(freq))==9, 'Expected nine distinct positive target frequencies.');
assert(Fs/2>44,'4-subband FBCCA up to 44 Hz requires a sampling rate above 88 Hz.');

%% 2. Select Oz (for PSD/Spectrogram) and multi-channel visual pool (Strategy 1 for CCA/FBCCA)
cleanLabels = lower(strtrim(string(chanLabels)));
[~, ozCh] = ismember("oz", cleanLabels);
assert(ozCh>0, 'Oz channel not found. Check chanLabels.');
channelNames = {'Oz'};

% Strategy 1: Occipital & parieto-occipital spatial pool (excludes frontal eye-blink channels)
occipitalPool = {'O1','Oz','O2','PO7','PO3','POz','PO4','PO8','Pz'};
[poolFound, poolIdx] = ismember(lower(string(occipitalPool)), cleanLabels);
candCh = poolIdx(poolFound);
candNames = occipitalPool(poolFound);

% Automatically validate each candidate channel (no NaNs, no flat lines, no railed >2.5x limit)
keepMask = false(size(candCh));
for c = 1:numel(candCh)
    chData = reshape(double(X(candCh(c),:,:)), steadyLen, numOnsetTrials);
    isFiniteCh = all(isfinite(chData(:)));
    trialStds = std(chData, 0, 1);
    trialPeaks = max(abs(chData - mean(chData,1)), [], 1);
    if candCh(c)==ozCh
        keepMask(c) = true;
    elseif isFiniteCh && all(trialStds>1e-6) && median(trialPeaks)<=2.5*artifactLimitUV
        keepMask(c) = true;
    end
end
ccaCh = candCh(keepMask);
ccaChanNames = candNames(keepMask);
numCcaCh = numel(ccaCh);
fprintf('Oz channel index: %d | Multi-channel CCA/FBCCA visual channels (%d): %s\n', ...
    ozCh, numCcaCh, strjoin(ccaChanNames, ', '));

% Steady-state [0.5, 4.5] s Oz data (steadyLen x numOnsetTrials) for PSD & Spectrogram figures
OzSteadyFull = reshape(double(X(ozCh,:,:)), steadyLen, numOnsetTrials);
assert(all(isfinite(OzSteadyFull(:))), 'Non-finite values in Oz data.');
OzSubTrials = reshape(OzSteadyFull, subLen, numSubTrials, numOnsetTrials);
OzSubTrials = OzSubTrials - mean(OzSubTrials, 1);

% Steady-state [0.5, 4.5] s Multi-Channel data (steadyLen x numCcaCh x numOnsetTrials) for CCA & FBCCA
XccaFull = permute(double(X(ccaCh,:,:)), [2 1 3]); % steadyLen x numCcaCh x numOnsetTrials
XccaSubTrials = reshape(XccaFull, subLen, numSubTrials, numCcaCh, numOnsetTrials);
XccaSubTrials = XccaSubTrials - mean(XccaSubTrials, 1); % Remove DC per 1-s sub-trial per channel

fprintf('Strategy 2 active: trimmed 0-%.1f s transient; prepared [%.1f, %.1f] s (%d samples) & %d x 1-s sub-trials.\n', ...
    latencyOffsetSec, steadyWindow(1), steadyWindow(2), steadyLen, numSubTrials);

outDir = fullfile(path,'SSVEP_Oz_NoToolbox');
if ~isfolder(outDir), mkdir(outDir); end

% Define the three latency-trimmed evaluation conditions:
%   1) Avg1to3sec  : Time-domain average of steady-state sub-trials 1..3 (0.5-3.5 s -> 1 s)
%   2) Avg1to4sec  : Time-domain average of steady-state sub-trials 1..4 (0.5-4.5 s -> 1 s)
%   3) NoAvg4p5sec : Direct steady-state [0.5, 4.5] s continuous 4.0-s window without slicing/averaging
%      (keeps file stem tag Avg1to3sec / Avg1to4sec / NoAvg4p5sec for voting-table continuity)
conditions = struct( ...
    'tag',         {'Avg1to3sec', 'Avg1to4sec', 'NoAvg4p5sec'}, ...
    'winSuffix',   {'0p5secWin', '0p5secWin', '2secWin'}, ...
    'label',       {'1-3 s Avg (0.5-3.5 s -> 1 s)', '1-4 s Avg (0.5-4.5 s -> 1 s)', 'No Average (Steady 0.5-4.5 s)'}, ...
    'shortName',   {'1-3s Avg', '1-4s Avg', 'NoAvg 0.5-4.5s'}, ...
    'modeDesc',    {'Sub-trials 1-3 (0.5-3.5 s avg -> 1 s)', 'Sub-trials 1-4 (0.5-4.5 s avg -> 1 s)', 'Direct 0.5-4.5 s (4.0 s steady-state)'}, ...
    'isAveraged',  {true, true, false}, ...
    'subIdx',      {1:3, 1:4, []}, ...
    'trialWindow', {[0 1], [0 1], steadyWindow}, ...
    'stftWinSec',  {0.5, 0.5, 2.0}, ...
    'timeLabel',   {'Time within averaged 1-s trial (s)', 'Time within averaged 1-s trial (s)', 'Time from stimulation onset (s)'});

% Strategy 3 parameters: 4 subbands with >=2 Hz passband guard around harmonics up to 42 Hz
subbands = [6 44; 14 44; 20 44; 28 44];
numBands = size(subbands,1);
bandWeights = (1:numBands).^(-1.25) + 0.25;
maxHarmonics = 4;
maxHarmonicHz = 42;
harmonicBaseWeights = [1.00, 0.50, 0.25, 0.15]; % Decreasing weights: 1f > 2f > 3f > 4f

numConds = numel(conditions);
numSummaryRows = numConds + 2; % 3 conditions + Hard Majority Vote + Strategy 4 Z-score Soft Vote
condCol = strings(numSummaryRows,1);
windowModeCol = strings(numSummaryRows,1);
nTrialsCol = zeros(numSummaryRows,1);
psdAccCol = zeros(numSummaryRows,1);
ccaAccCol = zeros(numSummaryRows,1);
fbAccCol = zeros(numSummaryRows,1);
diffAccCol = zeros(numSummaryRows,1);
condOutputs = repmat(struct( ...
    'tag','', 'label','', 'avgSubTrials',[], 'analysisWindow',[], 'D_Oz',[], 'X_CCA',[], ...
    'f',[], 'T',[], 'meanPSD',[], 'meanTF',[], 'TFdB',[], 'psdScore',[], 'ccaScore',[], ...
    'fbScore',[], 'predPSD',[], 'predCCA',[], 'predFB',[], 'accuracy',[], ...
    'CM',[], 'results',table()), numConds, 1);

for cIdx = 1:numConds
    condTag = conditions(cIdx).tag;
    winSuffix = conditions(cIdx).winSuffix;
    fileStem = sprintf('%s_%s',condTag,winSuffix);
    condLabel = conditions(cIdx).label;
    condShort = conditions(cIdx).shortName;
    avgSubTrials = conditions(cIdx).subIdx;
    analysisWindow = conditions(cIdx).trialWindow;
    stftWinSec = conditions(cIdx).stftWinSec;
    figOffset = 35*(cIdx-1);

    fprintf('\n============================================================\n');
    fprintf('Condition %d/%d: %s | Channels: %s\n', ...
        cIdx, numConds, condLabel, strjoin(ccaChanNames, ', '));
    fprintf('============================================================\n');

    if conditions(cIdx).isAveraged
        % Phase-coherent time-domain average across selected 1-s sub-trials
        D = reshape(mean(OzSubTrials(:,avgSubTrials,:),2), subLen, numOnsetTrials);
        Xcond = reshape(mean(XccaSubTrials(:,avgSubTrials,:,:),2), subLen, numCcaCh, numOnsetTrials);
    else
        % Direct continuous steady-state [0.5, 4.5] s waveform without slicing/averaging
        D = OzSteadyFull;
        Xcond = XccaFull;
    end
    D = D - mean(D,1);
    Xcond = Xcond - mean(Xcond,1);

    %% 3. Spectrogram: PSD of Oz for every trial
    window = round(stftWinSec*Fs);
    noverlap = round(0.75*window);
    nfft = max(window,round(2*Fs)); % 0.5 Hz grid at integer Fs
    assert(size(D,1)>=window,'Analysis data are shorter than the window.');
    win = 0.54 - 0.46*cos(2*pi*(0:window-1)'/window);
    for k = 1:numOnsetTrials
        [f,T,p] = localSpectrogramPSD(D(:,k),win,noverlap,nfft,Fs);
        if k==1
            P = zeros(size(p,1),size(p,2),numOnsetTrials);
        end
        P(:,:,k) = p; % Frequency x time x trial (uV^2/Hz)
    end
    T = T + analysisWindow(1);
    fprintf('Fs = %.2f Hz, Trial = %.2f s, Window = %d (%.2f s), Overlap = %d, NFFT = %d\n', ...
        Fs,diff(analysisWindow),window,stftWinSec,noverlap,nfft);

    %% 4. Average PSD in linear power, grouped by target digit
    meanTF = nan(numel(f),numel(T),9);
    meanPSD = nan(numel(f),9);
    trialCount = zeros(9,1);
    for k = 1:9
        trials = find(Y==k);
        trialCount(k) = numel(trials);
        if ~isempty(trials)
            meanTF(:,:,k) = mean(P(:,:,trials),3);
            meanPSD(:,k) = mean(meanTF(:,:,k),2);
        end
    end
    band = f>=1 & f<=min(40,Fs/2);
    assert(any(band),'No frequency bins in display range.');
    valid = trialCount>0;
    commonMax = max(meanPSD(band,valid),[],'all');
    commonMax = max(1.05*commonMax,eps);

    %% 5. Draw nine PSD line plots (Oz only)
    fig1 = figure('Color','w','Name',sprintf('Oz PSD (%s)',condShort), ...
        'Position',[70+figOffset 80 1200 800]);
    tl1 = tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
    for k = 1:9
        ax = nexttile(tl1); hold(ax,'on');
        if valid(k)
            plot(ax,f,meanPSD(:,k),'LineWidth',1.4,'Color',[0 0.447 0.741]);
        else
            text(ax,0.5,0.5,'No retained trials','Units','normalized', ...
                'HorizontalAlignment','center');
        end
        xline(ax,freq(k),'r--','LineWidth',1.3);
        xlim(ax,[1 min(40,Fs/2)]);
        ylim(ax,[0 commonMax]);
        grid(ax,'on');
        title(ax,sprintf('Digit %d | %g Hz | n=%d',k,freq(k),trialCount(k)));
    end
    xlabel(tl1,'Frequency (Hz)');
    ylabel(tl1,'PSD (\muV^2/Hz)');
    title(tl1,sprintf('Oz - Mean PSD from Spectrogram (%g s window) | %s',stftWinSec,condLabel));
    localSafeExport(fig1,fullfile(outDir,sprintf('SSVEP_Oz_PSD_%s.png',fileStem)),300);

    %% 6. Draw nine time-frequency maps (common dB scale)
    TFdB = nan(size(meanTF));
    TFdB(:,:,valid) = 10*log10(max(meanTF(:,:,valid),realmin('double')));
    showValues = TFdB(band,:,valid);
    cl = [min(showValues(:)) max(showValues(:))];
    if cl(1)==cl(2), cl = cl+[-1 1]; end
    fig2 = figure('Color','w','Name',sprintf('Oz Spectrogram (%s)',condShort), ...
        'Position',[90+figOffset 70 1200 800]);
    tl2 = tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
    colormap(fig2,turbo(256));
    for k = 1:9
        ax = nexttile(tl2); hold(ax,'on');
        if valid(k)
            imagesc(ax,T,f(band),TFdB(band,:,k));
        else
            text(ax,0.5,0.5,'No retained trials','Units','normalized', ...
                'HorizontalAlignment','center');
        end
        axis(ax,'xy');
        yline(ax,freq(k),'w--','LineWidth',1.3);
        xlim(ax,analysisWindow);
        ylim(ax,[1 min(40,Fs/2)]);
        caxis(ax,cl);
        title(ax,sprintf('Digit %d | %g Hz | n=%d',k,freq(k),trialCount(k)));
    end
    cb = colorbar(ax);
    cb.Layout.Tile = 'east';
    cb.Label.String = 'PSD (dB re 1 \muV^2/Hz)';
    xlabel(tl2,conditions(cIdx).timeLabel);
    ylabel(tl2,'Frequency (Hz)');
    title(tl2,sprintf('Oz - Mean Spectrogram (%g s window) | %s',stftWinSec,condLabel));
    localSafeExport(fig2,fullfile(outDir,sprintf('SSVEP_Oz_Spectrogram_%s.png',fileStem)),300);

    %% 7. Save spectrogram numerical data
    save(fullfile(outDir,sprintf('SSVEP_Oz_Spectrogram_%s.mat',fileStem)), ...
        'P','D','OzSteadyFull','OzSubTrials','avgSubTrials','condLabel','meanPSD','meanTF','TFdB', ...
        'f','T','Y','freq','trialCount','Fs','window','noverlap','nfft', ...
        'channelNames','ccaChanNames','analysisWindow','steadyWindow','fullWindow', ...
        'latencyOffsetSec','subTrialSec','numSubTrials');
    fprintf('Oz spectrogram analysis (%s) saved in %s\n',condShort,outDir);

    %% 8. Multi-Channel Harmonic-Weighted FBCCA, CCA and Oz Target-Bin PSD (Strategies 1 & 3)
    numTrials = numOnsetTrials;
    Tlen = size(Xcond,1);
    t = (0:Tlen-1)'/Fs;

    % Strategy 3: Build per-harmonic 2D orthonormal sin/cos bases QrefHarm{k,h}
    % so fundamental 1f always outweighs 2f/3f/4f (resolving 8 Hz vs 16 Hz subspace collision).
    QrefHarm = cell(9, maxHarmonics);
    harmFreqHz = nan(9, maxHarmonics);
    for k = 1:9
        for h = 1:maxHarmonics
            fkh = h * freq(k);
            if fkh <= maxHarmonicHz && fkh < Fs/2
                harmFreqHz(k,h) = fkh;
                refH = [sin(2*pi*fkh*t), cos(2*pi*fkh*t)];
                refH = refH - mean(refH,1);
                [QrefHarm{k,h}, ~] = qr(refH, 0);
            end
        end
    end

    % Normalized per-harmonic weights for wideband CCA (all harmonics <= 42 Hz)
    ccaHarmWeights = zeros(9, maxHarmonics);
    for k = 1:9
        activeH = isfinite(harmFreqHz(k,:));
        wRaw = harmonicBaseWeights .* activeH;
        ccaHarmWeights(k,:) = wRaw / sum(wRaw);
    end

    % Normalized per-(subband, digit) flat-passband harmonic weights for 4-subband FBCCA
    fbHarmWeights = zeros(numBands, 9, maxHarmonics);
    for m = 1:numBands
        for k = 1:9
            inBandH = isfinite(harmFreqHz(k,:)) & ...
                harmFreqHz(k,:) >= (subbands(m,1)+1.5) & ...
                harmFreqHz(k,:) <= (subbands(m,2)-1.5);
            if ~any(inBandH)
                inBandH = isfinite(harmFreqHz(k,:)) & ...
                    harmFreqHz(k,:) >= subbands(m,1) & ...
                    harmFreqHz(k,:) <= subbands(m,2);
            end
            if ~any(inBandH)
                inBandH = isfinite(harmFreqHz(k,:));
            end
            wRaw = harmonicBaseWeights .* inBandH;
            fbHarmWeights(m,k,:) = reshape(wRaw / sum(wRaw), 1, 1, maxHarmonics);
        end
    end

    % Filter all channels & trials per subband independently (reflection-padded zero-phase FIR)
    firOrder = 2*min(round(Fs/2), Tlen-1);
    X2d = reshape(Xcond, Tlen, numCcaCh*numTrials);
    Xfb = zeros(Tlen, numCcaCh, numTrials, numBands);
    for m = 1:numBands
        Y2d = localFIRBandpass(X2d, Fs, subbands(m,:), firOrder);
        Xfb(:,:,:,m) = reshape(Y2d, Tlen, numCcaCh, numTrials);
    end

    rho = zeros(numTrials, 9, numBands); % Weighted RMS harmonic correlation per subband
    ccaScore = zeros(numTrials, 9);
    psdScore = zeros(numTrials, 9);
    fbScore = zeros(numTrials, 9);
    trialPSD = reshape(mean(P,2), numel(f), numTrials);

    for i = 1:numTrials
        Xi = Xcond(:,:,i);
        [UxWide, hasRankWide] = localOrthonormalSpan(Xi);
        if ~hasRankWide
            error('Zero-rank EEG matrix in trial %d (%s).', i, condShort);
        end
        for k = 1:9
            [~,bin] = min(abs(f-freq(k)));
            psdScore(i,k) = trialPSD(bin,i);

            ccaSq = 0;
            for h = 1:maxHarmonics
                wkh = ccaHarmWeights(k,h);
                if wkh > 0
                    sv = svd(UxWide' * QrefHarm{k,h});
                    rkh = min(1, sv(1));
                    ccaSq = ccaSq + wkh * (rkh^2);
                end
            end
            ccaScore(i,k) = sqrt(ccaSq);
        end

        for m = 1:numBands
            Xim = Xfb(:,:,i,m);
            [Uxm, hasRankM] = localOrthonormalSpan(Xim);
            if ~hasRankM, continue; end
            for k = 1:9
                bandSq = 0;
                for h = 1:maxHarmonics
                    wmkh = fbHarmWeights(m,k,h);
                    if wmkh > 0
                        sv = svd(Uxm' * QrefHarm{k,h});
                        rkh = min(1, sv(1));
                        bandSq = bandSq + wmkh * (rkh^2);
                    end
                end
                rho(i,k,m) = sqrt(bandSq);
            end
            fbScore(i,:) = fbScore(i,:) + bandWeights(m) * (rho(i,:,m).^2);
        end
    end

    [~,predPSD] = max(psdScore,[],2);
    [~,predCCA] = max(ccaScore,[],2);
    [~,predFB]  = max(fbScore,[],2);
    correctCounts = [sum(predPSD==Y), sum(predCCA==Y), sum(predFB==Y)];
    accuracy = 100*correctCounts/numTrials;
    methods = {'PSD target bins','CCA','FBCCA'};
    for m = 1:3
        fprintf('%s (%s): %.2f%% (%d/%d)\n',methods{m},condShort,accuracy(m), ...
            correctCounts(m),numTrials);
    end

    trueHz = reshape(freq(Y),[],1);
    ccaHz = reshape(freq(predCCA),[],1);
    fbHz = reshape(freq(predFB),[],1);
    results = table((1:numTrials)',Y,answerEvent,trueHz,predPSD,predCCA,predFB, ...
        fbHz,predFB==Y,max(fbScore,[],2),'VariableNames', ...
        {'RetainedEpoch','TrueDigit','AnswerEvent','TrueHz','PSD_Digit', ...
        'CCA_Digit','FBCCA_Digit','FBCCA_Hz','FBCCA_Correct','FBCCA_MaxScore'});
    for k = 1:9
        results.(sprintf('Score_Digit%d',k)) = fbScore(:,k);
    end
    results.CCA_Hz = ccaHz;
    results.CCA_Correct = (predCCA==Y);
    results.CCA_MaxScore = max(ccaScore,[],2);
    for k = 1:9
        results.(sprintf('CCAScore_Digit%d',k)) = ccaScore(:,k);
    end
    disp(results(:,1:10));

    %% 9. Mean FBCCA score for each true digit
    meanFB = nan(9,9);
    for k = 1:9
        if any(Y==k), meanFB(k,:) = mean(fbScore(Y==k,:),1); end
    end
    fig3 = figure('Color','w','Name',sprintf('Oz FBCCA scores (%s)',condShort), ...
        'Position',[110+figOffset 60 1200 800]);
    tl3 = tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
    scoreMax = max(1.05*max(fbScore(:)),eps);
    for k = 1:9
        ax = nexttile(tl3); hold(ax,'on');
        if any(Y==k)
            b = bar(ax,1:9,meanFB(k,:),'FaceColor','flat');
            b.CData = repmat([0 0.447 0.741],9,1);
            b.CData(k,:) = [0.85 0.325 0.098];
        else
            text(ax,0.5,0.5,'No retained trials','Units','normalized', ...
                'HorizontalAlignment','center');
        end
        xlim(ax,[0.5 9.5]); ylim(ax,[0 scoreMax]);
        xticks(ax,1:9); xticklabels(ax,string(freq));
        grid(ax,'on');
        title(ax,sprintf('Digit %d | %g Hz | n=%d',k,freq(k),sum(Y==k)));
    end
    xlabel(tl3,'Candidate frequency (Hz), in digit order');
    ylabel(tl3,'Weighted harmonic FBCCA score');
    title(tl3,sprintf('FBCCA (%s ch) - Mean scores (orange = true target) | %s', ...
        strjoin(ccaChanNames,'+'), condLabel));
    localSafeExport(fig3,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Scores_%s.png',fileStem)),300);

    %% 10. FBCCA confusion matrix (counts) and accuracy comparison
    CM = accumarray([Y predFB],1,[9 9]);
    fig4 = figure('Color','w','Name',sprintf('Oz FBCCA confusion matrix (%s)',condShort));
    ax = axes('Parent',fig4);
    imagesc(ax,CM); axis(ax,'square'); colormap(ax,parula(256)); colorbar(ax);
    caxis(ax,[0 max(1,max(CM(:)))]);
    xticks(ax,1:9); yticks(ax,1:9);
    classText = arrayfun(@(d,fHz) sprintf('%d (%g Hz)',d,fHz), ...
        1:9,reshape(freq,1,[]),'UniformOutput',false);
    xticklabels(ax,classText); yticklabels(ax,classText); xtickangle(ax,45);
    xlabel(ax,'Predicted digit'); ylabel(ax,'True digit');
    title(ax,sprintf('FBCCA (%s) | Accuracy %.1f%% | n=%d',condShort,accuracy(3),numTrials));
    for r=1:9
        for c=1:9
            text(ax,c,r,num2str(CM(r,c)),'HorizontalAlignment','center', ...
                'Color','k','BackgroundColor','w','Margin',1);
        end
    end
    localSafeExport(fig4,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Confusion_%s.png',fileStem)),300);

    fig5 = figure('Color','w','Name',sprintf('Oz decoding accuracy (%s)',condShort));
    ax = axes('Parent',fig5);
    bar(ax,1:3,accuracy); ylim(ax,[0 110]); xticks(ax,1:3);
    xticklabels(ax,methods); ylabel(ax,'Accuracy (%)'); grid(ax,'on');
    yline(ax,100/9,'--','Uniform chance (1/9)');
    for k=1:3
        text(ax,k,accuracy(k)+2,sprintf('%.1f%%',accuracy(k)), ...
            'HorizontalAlignment','center');
    end
    title(ax,sprintf('Classification comparison (%s) | n=%d',condShort,numTrials));
    localSafeExport(fig5,fullfile(outDir,sprintf('SSVEP_Oz_Accuracy_Comparison_%s.png',fileStem)),300);

    %% 11. Export FBCCA numerical results
    weights = bandWeights;
    numHarmonics = maxHarmonics;
    writetable(results,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Results_%s.csv',fileStem)));
    save(fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_%s.mat',fileStem)), ...
        'Y','freq','Fs','ccaChanNames','subbands','firOrder','numHarmonics','harmonicBaseWeights', ...
        'weights','rho','psdScore','ccaScore','fbScore','meanFB','predPSD','predCCA','predFB', ...
        'accuracy','CM','results','analysisWindow','steadyWindow','fullWindow', ...
        'latencyOffsetSec','avgSubTrials','condLabel');
    fprintf('FBCCA results (%s) saved in %s\n',condShort,outDir);

    condCol(cIdx) = string(condLabel);
    windowModeCol(cIdx) = string(conditions(cIdx).modeDesc);
    nTrialsCol(cIdx) = numTrials;
    psdAccCol(cIdx) = accuracy(1);
    ccaAccCol(cIdx) = accuracy(2);
    fbAccCol(cIdx) = accuracy(3);
    diffAccCol(cIdx) = accuracy(3)-accuracy(2);

    condOutputs(cIdx).tag = condTag;
    condOutputs(cIdx).label = condLabel;
    condOutputs(cIdx).avgSubTrials = avgSubTrials;
    condOutputs(cIdx).analysisWindow = analysisWindow;
    condOutputs(cIdx).D_Oz = D;
    condOutputs(cIdx).X_CCA = Xcond;
    condOutputs(cIdx).f = f;
    condOutputs(cIdx).T = T;
    condOutputs(cIdx).meanPSD = meanPSD;
    condOutputs(cIdx).meanTF = meanTF;
    condOutputs(cIdx).TFdB = TFdB;
    condOutputs(cIdx).psdScore = psdScore;
    condOutputs(cIdx).ccaScore = ccaScore;
    condOutputs(cIdx).fbScore = fbScore;
    condOutputs(cIdx).predPSD = predPSD;
    condOutputs(cIdx).predCCA = predCCA;
    condOutputs(cIdx).predFB = predFB;
    condOutputs(cIdx).accuracy = accuracy;
    condOutputs(cIdx).CM = CM;
    condOutputs(cIdx).results = results;
end

%% 12. Strategy 4: Within-Trial Z-Score Soft Score Fusion & Voting Tables (FBCCA and CCA)
% Prior weights proportional to effective time information (no test-label tuning / zero leakage):
%   Cond 1 (0.5-3.5 s avg -> 1 s): 0.25
%   Cond 2 (0.5-4.5 s avg -> 1 s): 0.35
%   Cond 3 (0.5-4.5 s full 4.0 s): 0.40
softFusionWeights = [0.25, 0.35, 0.40];

[softPredFB, softScoreFB] = localZScoreSoftVote( ...
    condOutputs(1).fbScore, condOutputs(2).fbScore, condOutputs(3).fbScore, softFusionWeights);
[softPredCCA, softScoreCCA] = localZScoreSoftVote( ...
    condOutputs(1).ccaScore, condOutputs(2).ccaScore, condOutputs(3).ccaScore, softFusionWeights);
[softPredPSD, softScorePSD] = localZScoreSoftVote( ...
    condOutputs(1).psdScore, condOutputs(2).psdScore, condOutputs(3).psdScore, softFusionWeights);

% Also compute Hard Majority Vote for transparent side-by-side comparison in summaryTable
[hardPredFB, isTieFB] = localMajorityVote( ...
    [condOutputs(1).predFB, condOutputs(2).predFB, condOutputs(3).predFB], ...
    condOutputs(1).fbScore, condOutputs(2).fbScore, condOutputs(3).fbScore);
[hardPredCCA, isTieCCA] = localMajorityVote( ...
    [condOutputs(1).predCCA, condOutputs(2).predCCA, condOutputs(3).predCCA], ...
    condOutputs(1).ccaScore, condOutputs(2).ccaScore, condOutputs(3).ccaScore);
[hardPredPSD, ~] = localMajorityVote( ...
    [condOutputs(1).predPSD, condOutputs(2).predPSD, condOutputs(3).predPSD], ...
    condOutputs(1).psdScore, condOutputs(2).psdScore, condOutputs(3).psdScore);

hardAcc = 100*[mean(hardPredPSD==Y), mean(hardPredCCA==Y), mean(hardPredFB==Y)];
softAcc = 100*[mean(softPredPSD==Y), mean(softPredCCA==Y), mean(softPredFB==Y)];

condCol(numConds+1) = "Hard Majority Vote (Cond 1-3)";
windowModeCol(numConds+1) = "2-of-3 hard vote (tie -> raw score sum)";
nTrialsCol(numConds+1) = numOnsetTrials;
psdAccCol(numConds+1) = hardAcc(1);
ccaAccCol(numConds+1) = hardAcc(2);
fbAccCol(numConds+1) = hardAcc(3);
diffAccCol(numConds+1) = hardAcc(3) - hardAcc(2);

condCol(numConds+2) = "Soft Z-Score Vote (Cond 1-3)";
windowModeCol(numConds+2) = "Weighted Z-score fusion (0.25 / 0.35 / 0.40)";
nTrialsCol(numConds+2) = numOnsetTrials;
psdAccCol(numConds+2) = softAcc(1);
ccaAccCol(numConds+2) = softAcc(2);
fbAccCol(numConds+2) = softAcc(3);
diffAccCol(numConds+2) = softAcc(3) - softAcc(2);

voteRowLabels = { ...
    'Condition 1 (Avg1to3sec_0p5secWin)', ...
    'Condition 2 (Avg1to4sec_0p5secWin)', ...
    'Condition 3 (NoAvg4p5sec_2secWin)', ...
    'Output'};
trialVarNames = arrayfun(@(q) sprintf('Trial_%d',q), 1:numOnsetTrials, 'UniformOutput', false);
trialColLabels = arrayfun(@(q) sprintf('%d',q), 1:numOnsetTrials, 'UniformOutput', false);

% Output row uses Strategy 4 Soft Z-Score Vote
votePredFB = softPredFB;
votePredCCA = softPredCCA;
votePredPSD = softPredPSD;
voteAcc = softAcc;

voteMatrixFB = [ ...
    condOutputs(1).predFB(:)'; ...
    condOutputs(2).predFB(:)'; ...
    condOutputs(3).predFB(:)'; ...
    votePredFB(:)'];
votingTableFBCCA = array2table(voteMatrixFB, ...
    'RowNames', voteRowLabels, 'VariableNames', trialVarNames);

voteMatrixCCA = [ ...
    condOutputs(1).predCCA(:)'; ...
    condOutputs(2).predCCA(:)'; ...
    condOutputs(3).predCCA(:)'; ...
    votePredCCA(:)'];
votingTableCCA = array2table(voteMatrixCCA, ...
    'RowNames', voteRowLabels, 'VariableNames', trialVarNames);

fprintf('\n================ FBCCA 3-Condition Soft-Voting Table ================\n');
disp(votingTableFBCCA);
fprintf('FBCCA Soft Z-Score Vote Accuracy: %.2f%% (%d/%d) | Hard Vote: %.2f%% (%d/%d, ties=%d)\n', ...
    softAcc(3), sum(softPredFB==Y), numOnsetTrials, hardAcc(3), sum(hardPredFB==Y), numOnsetTrials, sum(isTieFB));

fprintf('\n================ CCA 3-Condition Soft-Voting Table ================\n');
disp(votingTableCCA);
fprintf('CCA   Soft Z-Score Vote Accuracy: %.2f%% (%d/%d) | Hard Vote: %.2f%% (%d/%d, ties=%d)\n', ...
    softAcc(2), sum(softPredCCA==Y), numOnsetTrials, hardAcc(2), sum(hardPredCCA==Y), numOnsetTrials, sum(isTieCCA));

% Draw visual table figures for both FBCCA and CCA (stacked vertically on screen)
figVoteW = min(1850, max(1000, 320 + 26*numOnsetTrials));
figVoteFB = localDrawVotingTableFigure(voteMatrixFB, voteRowLabels, trialColLabels, ...
    'FBCCA', softAcc(3), sum(softPredFB==Y), numOnsetTrials, [40 460 figVoteW 300]);
localSafeExport(figVoteFB,fullfile(outDir,'SSVEP_Oz_FBCCA_Voting_Table.png'),300);

figVoteCCA = localDrawVotingTableFigure(voteMatrixCCA, voteRowLabels, trialColLabels, ...
    'CCA', softAcc(2), sum(softPredCCA==Y), numOnsetTrials, [40 100 figVoteW 300]);
localSafeExport(figVoteCCA,fullfile(outDir,'SSVEP_Oz_CCA_Voting_Table.png'),300);
writetable(votingTableFBCCA,fullfile(outDir,'SSVEP_Oz_FBCCA_Voting_Table.csv'),'WriteRowNames',true);
writetable(votingTableCCA,fullfile(outDir,'SSVEP_Oz_CCA_Voting_Table.csv'),'WriteRowNames',true);
save(fullfile(outDir,'SSVEP_Oz_Voting_Results.mat'), ...
    'votingTableFBCCA','votingTableCCA','voteMatrixFB','voteMatrixCCA', ...
    'votePredFB','votePredCCA','votePredPSD','softScoreFB','softScoreCCA','softScorePSD', ...
    'hardPredFB','hardPredCCA','hardPredPSD','softFusionWeights','softAcc','hardAcc', ...
    'ccaChanNames','latencyOffsetSec','steadyWindow','Y','freq');

%% 13. Summary accuracy comparison across all 3 conditions + Hard Vote + Soft Z-Score Vote
summaryTable = table(condCol,windowModeCol,nTrialsCol,psdAccCol,ccaAccCol,fbAccCol,diffAccCol, ...
    'VariableNames',{'Condition','WindowProcessing','NumTrials','PSD_Accuracy_Pct', ...
    'CCA_Accuracy_Pct','FBCCA_Accuracy_Pct','FBCCA_minus_CCA_Pct'});
fprintf('\n================ 3-Condition + Voting Summary Comparison ================\n');
disp(summaryTable);
writetable(summaryTable,fullfile(outDir,'SSVEP_Oz_Summary_3Conditions.csv'));
fprintf('Voting tables and summary saved in %s\n',outDir);

%% Local functions: base MATLAB only
function [Ux, hasRank] = localOrthonormalSpan(X)
% Orthonormal column basis of zero-mean multi-channel EEG matrix X (T x C) via economy SVD.
X = X - mean(X,1);
[U, S, ~] = svd(X, 'econ');
s = diag(S);
if isempty(s) || s(1)==0
    Ux = zeros(size(X,1), 0);
    hasRank = false;
    return;
end
tol = max(size(X)) * eps(s(1));
Ux = U(:, s > tol);
hasRank = ~isempty(Ux);
end

function [softPred, fusedZ] = localZScoreSoftVote(S1, S2, S3, wCond)
% Within-trial Z-score normalization across the 9 candidates followed by weighted fusion.
Z1 = localRowZScore(S1);
Z2 = localRowZScore(S2);
Z3 = localRowZScore(S3);
fusedZ = wCond(1)*Z1 + wCond(2)*Z2 + wCond(3)*Z3;
[~, softPred] = max(fusedZ, [], 2);
end

function Z = localRowZScore(S)
mu = mean(S, 2);
sd = std(S, 0, 2);
sd(sd == 0) = 1;
Z = (S - mu) ./ sd;
end

function [f,T,P] = localSpectrogramPSD(x,w,noverlap,nfft,Fs)
% One-sided PSD in input units squared per Hz. No zero-padded end segments.
x = double(x(:));
w = double(w(:));
L = numel(w);
hop = L-noverlap;
assert(hop>0 && nfft>=L && numel(x)>=L,'Invalid STFT settings.');
starts = 1:hop:(numel(x)-L+1);
Nf = floor(nfft/2)+1;
f = (0:Nf-1)'*Fs/nfft;
T = ((starts-1)+L/2)/Fs;
P = zeros(Nf,numel(starts));
scale = Fs*sum(w.^2);
for j = 1:numel(starts)
    seg = x(starts(j):starts(j)+L-1).*w;
    z = fft(seg,nfft);
    p = abs(z(1:Nf)).^2/scale;
    if mod(nfft,2)==0
        p(2:end-1) = 2*p(2:end-1);
    else
        p(2:end) = 2*p(2:end);
    end
    P(:,j) = p;
end
end

function Y = localFIRBandpass(X,Fs,band,ord)
% Even order gives an odd-length symmetric kernel, centered at zero delay.
assert(band(1)>0 && band(2)<Fs/2 && band(2)>band(1),'Invalid FIR band.');
assert(mod(ord,2)==0 && ord>=2 && size(X,1)>ord/2,'Invalid FIR order.');
M = ord/2;
n = (-M:M)';
fl = band(1);
fh = band(2);
h = zeros(size(n));
ix = n~=0;
h(ix) = (sin(2*pi*fh*n(ix)/Fs)-sin(2*pi*fl*n(ix)/Fs))./(pi*n(ix));
h(~ix) = 2*(fh-fl)/Fs;
h = h.*(0.54+0.46*cos(pi*n/M));
fc = (fl+fh)/2;
h = h/abs(sum(h.*exp(-1i*2*pi*fc*n/Fs)));
Xp = [flipud(X(2:M+1,:)); X; flipud(X(end-M:end-1,:))];
Y = conv2(Xp,h,'valid');
end

function [votePred,isTie] = localMajorityVote(Pmat,S1,S2,S3)
% 3-condition hard majority vote; 1:1:1 ties broken by Z-score sum.
nTrials = size(Pmat,1);
votePred = zeros(nTrials,1);
isTie = false(nTrials,1);
totalZ = localRowZScore(S1) + localRowZScore(S2) + localRowZScore(S3);
for i = 1:nTrials
    counts = accumarray(Pmat(i,:)',1,[9 1]);
    maxVotes = max(counts);
    candidates = find(counts==maxVotes);
    if isscalar(candidates)
        votePred(i) = candidates;
    else
        isTie(i) = true;
        [~,bestIdx] = max(totalZ(i,candidates));
        votePred(i) = candidates(bestIdx);
    end
end
end

function figVote = localDrawVotingTableFigure(voteMatrix,rowLabels,colLabels,methodName,accPct,nCorrect,nTrials,figPos)
% Render a 4 x N visual voting table (rows = Condition 1..3 & Output; cols = Trial 1..N).
figVote = figure('Color','w','Name',sprintf('Oz %s Voting Table',methodName),'Position',figPos);
tlVote = tiledlayout(figVote,1,1,'Padding','compact');
axVote = nexttile(tlVote);
hold(axVote,'on');
axis(axVote,'ij');

rowColors = [1 1 1; 0.96 0.98 1.00; 1 1 1; 1.00 0.94 0.84];
for r = 1:4
    patch(axVote, [0.5, nTrials+0.5, nTrials+0.5, 0.5], ...
        [r-0.5, r-0.5, r+0.5, r+0.5], rowColors(r,:), 'EdgeColor', 'none');
end
for c = 0:nTrials
    line(axVote, [c+0.5, c+0.5], [0.5, 4.5], 'Color', [0.78 0.78 0.78], 'LineWidth', 0.7);
end
for r = 0:4
    lw = 0.8;
    if r==0 || r==3 || r==4, lw = 1.4; end
    line(axVote, [0.5, nTrials+0.5], [r+0.5, r+0.5], 'Color', [0.35 0.35 0.35], 'LineWidth', lw);
end

cellFontSz = max(6.5, min(10.5, floor(480/max(nTrials,1))));
for r = 1:4
    fw = 'normal';
    if r==4, fw = 'bold'; end
    for c = 1:nTrials
        text(axVote, c, r, sprintf('%d',voteMatrix(r,c)), ...
            'HorizontalAlignment','center','VerticalAlignment','middle', ...
            'FontSize',cellFontSz,'FontWeight',fw,'Color',[0.1 0.1 0.1]);
    end
end

xlim(axVote,[0.5, nTrials+0.5]);
ylim(axVote,[0.5, 4.5]);
xticks(axVote,1:nTrials);
xticklabels(axVote,colLabels);
yticks(axVote,1:4);
yticklabels(axVote,rowLabels);
axVote.XAxisLocation = 'top';
axVote.TickLength = [0 0];
axVote.TickLabelInterpreter = 'none';
xlabel(axVote,'Trial Index');
title(axVote,sprintf('%s 3-Condition Soft-Voting Table | Accuracy: %.2f%% (%d/%d)', ...
    methodName,accPct,nCorrect,nTrials),'Interpreter','none');
end

function localSafeExport(figHandle,filePath,dpi)
% Flush pending graphics events and guard against figures closed during execution.
if ~isempty(figHandle) && all(isgraphics(figHandle))
    drawnow;
    if all(isgraphics(figHandle))
        exportgraphics(figHandle,filePath,'Resolution',dpi);
    else
        warning('Figure was closed before export completed; skipped saving %s',filePath);
    end
else
    warning('Figure handle is no longer valid (closed early); skipped saving %s',filePath);
end
end
