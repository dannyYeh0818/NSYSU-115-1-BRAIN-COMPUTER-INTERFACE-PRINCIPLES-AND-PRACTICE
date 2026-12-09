%% Sudoku SSVEP - Oz 3-Condition Analysis & Majority Voting (1-3 s Avg, 1-4 s Avg, Direct 4.5 s)
% Requires EEGLAB and firfilt for original continuous SET files.
% Evaluates three conditions on the exact same retained onset trials, then runs majority voting:
%   1) Avg1to3sec   : Slice 0-4 s into four 1-s sub-trials, average sub-trials 1..3 (0-3 s -> 1 s)
%   2) Avg1to4sec   : Slice 0-4 s into four 1-s sub-trials, average sub-trials 1..4 (0-4 s -> 1 s)
%   3) NoAvg4p5sec  : Original un-sliced 0-4.5 s trial directly without averaging (4.5 s)
%   4) Majority Vote: 3-condition majority vote (1:1:1 ties broken by 3-condition score sum)
% STFT and symmetric FIR filter bank use base MATLAB (no Signal Processing Toolbox).
clear; clc; close all;

%% 1. Load the preprocessed EEGLAB SET file (0-4.5 s window covering both 4.5 s and 4 x 1-s sub-trials)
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
fullWindow = [0 4.5];    % Original 4.5-s window from Event 11 (end exclusive)
subTrialSec = 1;         % 1 second per sliced sub-trial
numSubTrials = 4;        % 4 sub-trials from 0-4 s: 0-1, 1-2, 2-3, 3-4 s
answerCodes = 201:209;   % Digit 1..9: change only if confirmed by stimulus code
artifactLimitUV = 100;   % Oz peak absolute amplitude limit (uV)

assert(numel(answerCodes)==9 && numel(unique(answerCodes))==9, ...
    'answerCodes must contain nine distinct verified hardware codes.');
assert(isscalar(artifactLimitUV) && artifactLimitUV>0, ...
    'artifactLimitUV must be positive.');

% Use the labels stored by Sudoku_SSVEP_Preprocessing_4p5sec.m.
% The answer event occurs AFTER stimulation; it may not exist inside an epoch.
if isfield(EEG,'etc') && isfield(EEG.etc,'sudoku') && ...
        isfield(EEG.etc.sudoku,'labels')
    info = EEG.etc.sudoku;
    if isfield(info,'freq'), freq = double(info.freq(:))'; end
    labels = info.labels;
    Y = double(labels.AnswerNum(:));
    answerEvent = 200+Y; % Original preprocessed label convention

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

    % Make sure artifact rejection was performed over the 0-4.5 s window.
    assert(isfield(info,'analysisWindow') && ...
        isequal(double(info.analysisWindow(:))', fullWindow), ...
        'Re-run Sudoku_SSVEP_Preprocessing_4p5sec.m on continuous EEG first.');

    subLen = round(subTrialSec*Fs);
    i0 = round((fullWindow(1)-EEG.xmin)*Fs)+1;
    N = round(diff(fullWindow)*Fs);
    idx = i0:(i0+N-1);
    assert(idx(1)>=1 && idx(end)<=EEG.pnts, ...
        'The SET epochs do not contain the 0-4.5 s analysis window.');
    X = EEG.data(:,idx,:);
else
    % Fallback for ORIGINAL CONTINUOUS SET files with hardware events.
    % Filter before extraction, only when the preprocessed metadata is absent.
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
    N = round(diff(fullWindow)*Fs);
    X = zeros(EEG.nbchan,N,0,'single');
    Y = zeros(0,1);
    answerEvent = zeros(0,1);

    % Oz-only analysis: reject artifacts using Oz, not EOG/ECG/other channels.
    oz = find(strcmpi(strtrim(string(chanLabels)),"Oz"),1);
    assert(~isempty(oz),'Oz channel not found. Check chanLabels.');

    % Show actual events, even if no valid trial can be extracted.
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
        % Never borrow a label from the next trial. Event 10 starts a new cue.
        nextTrial = find((codes==10 | codes==11) & (1:numel(codes))>a,1,'first');
        if isempty(nextTrial), nextTrial = numel(codes)+1; end
        trialEvents = a+1:nextTrial-1;

        % Event 10 is useful for diagnostics but is not required for extraction.
        p = find(codes(1:a-1)==10 | codes(1:a-1)==11,1,'last');
        if ~isempty(p) && codes(p)==10
            cueDuration(j) = (lat(a)-lat(p))/Fs;
        end

        % Allow intervening unrelated events, but require the actual end marker.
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

        % Verify that the complete requested 4.5 s is available BEFORE Event 20.
        i0 = round(lat(a)+fullWindow(1)*Fs);
        idx = i0:(i0+N-1);
        if idx(1)<1 || idx(end)>EEG.pnts || idx(end)>=lat(b)
            reason(j) = "Incomplete 4.5 s stimulation window";
            continue;
        end
        d = double(EEG.data(:,idx));
        xOz = d(oz,:);
        if any(~isfinite(xOz))
            reason(j) = "Non-finite Oz data";
            continue;
        end
        peakOz(j) = max(abs(xOz));
        if peakOz(j)>artifactLimitUV
            reason(j) = "Oz artifact above threshold";
            continue;
        end
        if norm(xOz-mean(xOz))==0
            reason(j) = "Flat Oz signal";
            continue;
        end
        xOzSubs = reshape(xOz(1:numSubTrials*subLen),subLen,numSubTrials);
        if any(sqrt(sum((xOzSubs-mean(xOzSubs,1)).^2,1))==0)
            reason(j) = "Flat Oz signal in 1-s sub-trial";
            continue;
        end
        X(:,:,end+1) = single(d);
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
assert(numSubTrials*subLen<=size(X,2) && abs(subLen/Fs - subTrialSec)<1e-6, ...
    'Sampling rate must yield an exact integer number of samples per 1-s sub-trial within 0-4.5 s.');
assert(numel(freq)==9 && all(isfinite(freq)) && all(freq>0) && ...
    numel(unique(freq))==9, 'Expected nine distinct positive target frequencies.');
assert(2*max(freq)<Fs/2,'Sampling rate is too low for two reference harmonics.');

%% 2. Find Oz channel and prepare both 4.5-s full trials and 4 x 1-s sub-trials
wanted = {'Oz'};
[found, ch] = ismember(lower(string(wanted)), ...
    lower(strtrim(string(chanLabels))));
if ~all(found)
    warning('Missing channels: %s', strjoin(wanted(~found), ', '));
end
ch = ch(found);
channelNames = wanted(found);
assert(~isempty(ch), 'Oz channel not found. Check chanLabels.');

% Full 0-4.5 s Oz waveform per onset trial (used directly by Condition 3: NoAvg4p5sec)
OzFull = reshape(double(X(ch,:,:)),size(X,2),numOnsetTrials);
assert(all(isfinite(OzFull(:))), 'Non-finite values in Oz data.');

% Slice 0-4 s of each onset trial into four 1-s sub-trials (used by Conditions 1 & 2):
%   OzSubTrials(:, 1, i): 0-1 s (Sub-trial 1)
%   OzSubTrials(:, 2, i): 1-2 s (Sub-trial 2)
%   OzSubTrials(:, 3, i): 2-3 s (Sub-trial 3)
%   OzSubTrials(:, 4, i): 3-4 s (Sub-trial 4)
OzSubTrials = reshape(OzFull(1:numSubTrials*subLen,:),subLen,numSubTrials,numOnsetTrials);
OzSubTrials = OzSubTrials - mean(OzSubTrials,1); % Remove DC per 1-s sub-trial
fprintf('Prepared %d retained onset trials: full 4.5-s trials (%d samples) and %d x 1-s sub-trials (%d samples each).\n', ...
    numOnsetTrials,size(OzFull,1),numSubTrials,subLen);

outDir = fullfile(path,'SSVEP_Oz_NoToolbox');
if ~isfolder(outDir), mkdir(outDir); end

% Define the three evaluation conditions:
%   1) Avg1to3sec  : Time-domain average of 1-s sub-trials 1..3 (0-1, 1-2, 2-3 s) -> 1 s waveform
%   2) Avg1to4sec  : Time-domain average of 1-s sub-trials 1..4 (0-1, 1-2, 2-3, 3-4 s) -> 1 s waveform
%   3) NoAvg4p5sec : Original un-sliced 0-4.5 s waveform directly without averaging -> 4.5 s waveform
conditions = struct( ...
    'tag',         {'Avg1to3sec', 'Avg1to4sec', 'NoAvg4p5sec'}, ...
    'winSuffix',   {'0p5secWin', '0p5secWin', '2secWin'}, ...
    'label',       {'1-3 s Average (Sub-trials 1-3)', '1-4 s Average (Sub-trials 1-4)', 'No Average (Original 0-4.5 s)'}, ...
    'shortName',   {'1-3s Avg', '1-4s Avg', 'NoAvg 4.5s'}, ...
    'modeDesc',    {'Sub-trials 1-3 (0-3 s avg -> 1 s)', 'Sub-trials 1-4 (0-4 s avg -> 1 s)', 'Direct 0-4.5 s (no slicing/averaging)'}, ...
    'isAveraged',  {true, true, false}, ...
    'subIdx',      {1:3, 1:4, []}, ...
    'trialWindow', {[0 1], [0 1], fullWindow}, ...
    'stftWinSec',  {0.5, 0.5, 2.0}, ...
    'timeLabel',   {'Time within averaged 1-s trial (s)', 'Time within averaged 1-s trial (s)', 'Time from stimulation onset (s)'});

numConds = numel(conditions);
numSummaryRows = numConds + 1; % 3 conditions + 1 majority-vote row
condCol = strings(numSummaryRows,1);
windowModeCol = strings(numSummaryRows,1);
nTrialsCol = zeros(numSummaryRows,1);
psdAccCol = zeros(numSummaryRows,1);
ccaAccCol = zeros(numSummaryRows,1);
fbAccCol = zeros(numSummaryRows,1);
diffAccCol = zeros(numSummaryRows,1);
condOutputs = repmat(struct( ...
    'tag','', 'label','', 'avgSubTrials',[], 'analysisWindow',[], 'D',[], 'f',[], 'T',[], ...
    'meanPSD',[], 'meanTF',[], 'TFdB',[], 'psdScore',[], 'ccaScore',[], ...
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
    fprintf('Condition %d/%d: %s\n',cIdx,numConds,condLabel);
    fprintf('============================================================\n');

    if conditions(cIdx).isAveraged
        % Time-domain waveform averaging across selected 1-s sub-trials within each onset trial.
        D = reshape(mean(OzSubTrials(:,avgSubTrials,:),2),subLen,numOnsetTrials);
    else
        % Original un-sliced 0-4.5 s trial directly without averaging.
        D = OzFull;
    end
    D = D - mean(D,1); % Remove DC separately per trial

    %% 3. Spectrogram: PSD of Oz for every trial
    % Avg conditions (1 s trial) : 0.5 s Hamming window, 75% overlap, NFFT = 2*Fs (0.5 Hz grid).
    % Direct 4.5 s condition     : 2.0 s Hamming window, 75% overlap, NFFT = 2*Fs (0.5 Hz grid).
    window = round(stftWinSec*Fs);
    noverlap = round(0.75*window);
    nfft = max(window,round(2*Fs));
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
            meanTF(:,:,k) = mean(P(:,:,trials),3); % Average trials first
            meanPSD(:,k) = mean(meanTF(:,:,k),2); % Average time windows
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

    %% 6. Draw nine time-frequency maps (common dB scale)
    % Convert only AFTER averaging the linear PSD.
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

    %% 7. Save spectrogram figures and numerical data
    exportgraphics(fig1,fullfile(outDir,sprintf('SSVEP_Oz_PSD_%s.png',fileStem)),'Resolution',300);
    exportgraphics(fig2,fullfile(outDir,sprintf('SSVEP_Oz_Spectrogram_%s.png',fileStem)),'Resolution',300);
    save(fullfile(outDir,sprintf('SSVEP_Oz_Spectrogram_%s.mat',fileStem)), ...
        'P','D','OzFull','OzSubTrials','avgSubTrials','condLabel','meanPSD','meanTF','TFdB', ...
        'f','T','Y','freq','trialCount','Fs','window','noverlap','nfft', ...
        'channelNames','analysisWindow','fullWindow','subTrialSec','numSubTrials');
    fprintf('Oz spectrogram analysis (%s) saved in %s\n',condShort,outDir);

    %% 8. Oz-only FBCCA, standard CCA and target-bin PSD comparison
    % Offline analysis. Filter-bank parameters adapted to the 1-45 Hz input.
    % Reference: Chen et al., J Neural Eng 12 (2015) 046008.
    assert(Fs/2>40,'FBCCA requires a sampling rate above 80 Hz.');
    subbands = [6 40; 14 40; 22 40];
    numHarmonics = 2;
    numBands = size(subbands,1);
    weights = (1:numBands).^(-1.25) + 0.25;
    numTrials = numOnsetTrials;
    t = (0:size(D,1)-1)'/Fs;

    % Each reference contains sin/cos at f and 2f. QR forms an orthonormal
    % basis for centered references. For a SINGLE EEG channel, the maximum
    % canonical correlation is norm(Q'x)/norm(x), exactly equivalent to CCA.
    Qref = cell(1,9);
    for k = 1:9
        ref = zeros(numel(t),2*numHarmonics);
        for h = 1:numHarmonics
            ref(:,2*h-1) = sin(2*pi*h*freq(k)*t);
            ref(:,2*h)   = cos(2*pi*h*freq(k)*t);
        end
        ref = ref - mean(ref,1);
        [Qref{k},~] = qr(ref,0);
    end

    % Symmetric windowed-sinc FIR bandpass with centered convolution.
    % Filter complete trial windows independently with reflected endpoints.
    firOrder = 2*min(round(Fs/2),size(D,1)-1);
    Dfb = zeros(size(D,1),numTrials,numBands);
    for m = 1:numBands
        Dfb(:,:,m) = localFIRBandpass(D,Fs,subbands(m,:),firOrder);
    end

    rho = zeros(numTrials,9,numBands);
    ccaScore = zeros(numTrials,9);
    psdScore = zeros(numTrials,9);
    fbScore = zeros(numTrials,9);
    trialPSD = reshape(mean(P,2),numel(f),numTrials);
    for i = 1:numTrials
        x = D(:,i) - mean(D(:,i));
        nx = norm(x);
        if nx==0, error('Flat Oz signal in trial %d (%s).',i,condShort); end
        for k = 1:9
            [~,bin] = min(abs(f-freq(k)));
            psdScore(i,k) = trialPSD(bin,i);
            ccaScore(i,k) = min(1,norm(Qref{k}'*x)/nx);
        end
        for m = 1:numBands
            x = Dfb(:,i,m);
            x = x-mean(x);
            nx = norm(x);
            if nx==0, continue; end
            for k = 1:9
                rho(i,k,m) = min(1,norm(Qref{k}'*x)/nx);
            end
            fbScore(i,:) = fbScore(i,:) + weights(m)*rho(i,:,m).^2;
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

    % Ground truth is ONLY used to evaluate predictions, never compute scores.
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
    ylabel(tl3,'Weighted squared CCA score');
    title(tl3,sprintf('Oz FBCCA - Mean scores (orange = true target) | %s',condLabel));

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
    title(ax,sprintf('Oz FBCCA (%s) | Accuracy %.1f%% | n=%d',condShort,accuracy(3),numTrials));
    for r=1:9
        for c=1:9
            % Outline text on a white background for readability at all colors.
            text(ax,c,r,num2str(CM(r,c)),'HorizontalAlignment','center', ...
                'Color','k','BackgroundColor','w','Margin',1);
        end
    end

    fig5 = figure('Color','w','Name',sprintf('Oz decoding accuracy (%s)',condShort));
    ax = axes('Parent',fig5);
    bar(ax,1:3,accuracy); ylim(ax,[0 110]); xticks(ax,1:3);
    xticklabels(ax,methods); ylabel(ax,'Accuracy (%)'); grid(ax,'on');
    yline(ax,100/9,'--','Uniform chance (1/9)');
    for k=1:3
        text(ax,k,accuracy(k)+2,sprintf('%.1f%%',accuracy(k)), ...
            'HorizontalAlignment','center');
    end
    title(ax,sprintf('Oz classification comparison (%s) | n=%d',condShort,numTrials));

    %% 11. Export FBCCA analysis
    exportgraphics(fig3,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Scores_%s.png',fileStem)),'Resolution',300);
    exportgraphics(fig4,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Confusion_%s.png',fileStem)),'Resolution',300);
    exportgraphics(fig5,fullfile(outDir,sprintf('SSVEP_Oz_Accuracy_Comparison_%s.png',fileStem)),'Resolution',300);
    writetable(results,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Results_%s.csv',fileStem)));
    save(fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_%s.mat',fileStem)), ...
        'Y','freq','Fs','subbands','firOrder','numHarmonics','weights','rho','psdScore', ...
        'ccaScore','fbScore','meanFB','predPSD','predCCA','predFB','accuracy','CM', ...
        'results','analysisWindow','fullWindow','avgSubTrials','condLabel');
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
    condOutputs(cIdx).D = D;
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

%% 12. 3-Condition Majority Voting (rows = Condition 1, 2, 3 & Output; cols = Trial 1..N)
% Majority vote across the 3 conditions; 1:1:1 ties are broken by highest 3-condition score sum.
[votePredFB, isTieFB, voteCountsFB, sumScoreFB] = localMajorityVote( ...
    [condOutputs(1).predFB, condOutputs(2).predFB, condOutputs(3).predFB], ...
    condOutputs(1).fbScore, condOutputs(2).fbScore, condOutputs(3).fbScore);
[votePredCCA, isTieCCA, voteCountsCCA, sumScoreCCA] = localMajorityVote( ...
    [condOutputs(1).predCCA, condOutputs(2).predCCA, condOutputs(3).predCCA], ...
    condOutputs(1).ccaScore, condOutputs(2).ccaScore, condOutputs(3).ccaScore);
[votePredPSD, isTiePSD, ~, ~] = localMajorityVote( ...
    [condOutputs(1).predPSD, condOutputs(2).predPSD, condOutputs(3).predPSD], ...
    condOutputs(1).psdScore, condOutputs(2).psdScore, condOutputs(3).psdScore);

voteAcc = 100*[mean(votePredPSD==Y), mean(votePredCCA==Y), mean(votePredFB==Y)];
condCol(numSummaryRows) = "Majority Vote (Cond 1-3)";
windowModeCol(numSummaryRows) = "Majority vote (tie -> sum of 3 scores)";
nTrialsCol(numSummaryRows) = numOnsetTrials;
psdAccCol(numSummaryRows) = voteAcc(1);
ccaAccCol(numSummaryRows) = voteAcc(2);
fbAccCol(numSummaryRows) = voteAcc(3);
diffAccCol(numSummaryRows) = voteAcc(3) - voteAcc(2);

voteRowLabels = { ...
    'Condition 1 (Avg1to3sec_0p5secWin)', ...
    'Condition 2 (Avg1to4sec_0p5secWin)', ...
    'Condition 3 (NoAvg4p5sec_2secWin)', ...
    'Output'};
trialVarNames = arrayfun(@(q) sprintf('Trial_%d',q), 1:numOnsetTrials, 'UniformOutput', false);
trialColLabels = arrayfun(@(q) sprintf('%d',q), 1:numOnsetTrials, 'UniformOutput', false);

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

fprintf('\n================ FBCCA 3-Condition Voting Table ================\n');
disp(votingTableFBCCA);
fprintf('FBCCA Majority Vote Accuracy: %.2f%% (%d/%d) | 1:1:1 ties broken by score sum: %d\n', ...
    voteAcc(3), sum(votePredFB==Y), numOnsetTrials, sum(isTieFB));

fprintf('\n================ CCA 3-Condition Voting Table ================\n');
disp(votingTableCCA);
fprintf('CCA   Majority Vote Accuracy: %.2f%% (%d/%d) | 1:1:1 ties broken by score sum: %d\n', ...
    voteAcc(2), sum(votePredCCA==Y), numOnsetTrials, sum(isTieCCA));

% Draw visual table figures for both FBCCA and CCA (stacked vertically on screen for direct comparison)
figVoteW = min(1850, max(1000, 320 + 26*numOnsetTrials));
figVoteFB = localDrawVotingTableFigure(voteMatrixFB, voteRowLabels, trialColLabels, ...
    'FBCCA', voteAcc(3), sum(votePredFB==Y), numOnsetTrials, [40 460 figVoteW 300]);
figVoteCCA = localDrawVotingTableFigure(voteMatrixCCA, voteRowLabels, trialColLabels, ...
    'CCA', voteAcc(2), sum(votePredCCA==Y), numOnsetTrials, [40 100 figVoteW 300]);

exportgraphics(figVoteFB,fullfile(outDir,'SSVEP_Oz_FBCCA_Voting_Table.png'),'Resolution',300);
exportgraphics(figVoteCCA,fullfile(outDir,'SSVEP_Oz_CCA_Voting_Table.png'),'Resolution',300);
writetable(votingTableFBCCA,fullfile(outDir,'SSVEP_Oz_FBCCA_Voting_Table.csv'),'WriteRowNames',true);
writetable(votingTableCCA,fullfile(outDir,'SSVEP_Oz_CCA_Voting_Table.csv'),'WriteRowNames',true);
save(fullfile(outDir,'SSVEP_Oz_Voting_Results.mat'), ...
    'votingTableFBCCA','votingTableCCA','voteMatrixFB','voteMatrixCCA', ...
    'votePredFB','votePredCCA','votePredPSD','isTieFB','isTieCCA','isTiePSD', ...
    'voteCountsFB','voteCountsCCA','sumScoreFB','sumScoreCCA','voteAcc','Y','freq');

%% 13. Summary accuracy comparison across all 3 conditions + Majority Vote
summaryTable = table(condCol,windowModeCol,nTrialsCol,psdAccCol,ccaAccCol,fbAccCol,diffAccCol, ...
    'VariableNames',{'Condition','WindowProcessing','NumTrials','PSD_Accuracy_Pct', ...
    'CCA_Accuracy_Pct','FBCCA_Accuracy_Pct','FBCCA_minus_CCA_Pct'});
fprintf('\n================ 3-Condition + Voting Summary Comparison ================\n');
disp(summaryTable);
writetable(summaryTable,fullfile(outDir,'SSVEP_Oz_Summary_3Conditions.csv'));
fprintf('Voting table and summary saved in %s\n',outDir);

%% Local functions: base MATLAB only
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
        p(2:end-1) = 2*p(2:end-1); % exclude DC and Nyquist
    else
        p(2:end) = 2*p(2:end); % exclude DC only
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
% Symmetric Hamming window, implemented without hamming().
h = h.*(0.54+0.46*cos(pi*n/M));
% Unit gain at the center of the passband.
fc = (fl+fh)/2;
h = h/abs(sum(h.*exp(-1i*2*pi*fc*n/Fs)));
% Reflection padding to reduce edge artifacts; never mix different trials.
Xp = [flipud(X(2:M+1,:)); X; flipud(X(end-M:end-1,:))];
Y = conv2(Xp,h,'valid');
end

function [votePred,isTie,voteCountsAll,totalScore] = localMajorityVote(Pmat,S1,S2,S3)
% 3-condition majority vote; 1:1:1 ties broken by highest 3-condition score sum.
nTrials = size(Pmat,1);
votePred = zeros(nTrials,1);
isTie = false(nTrials,1);
voteCountsAll = zeros(nTrials,9);
totalScore = S1 + S2 + S3;
for i = 1:nTrials
    counts = accumarray(Pmat(i,:)',1,[9 1]);
    voteCountsAll(i,:) = counts';
    maxVotes = max(counts);
    candidates = find(counts==maxVotes);
    if isscalar(candidates)
        votePred(i) = candidates;
    else
        isTie(i) = true;
        [~,bestIdx] = max(totalScore(i,candidates));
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
title(axVote,sprintf('Oz %s 3-Condition Voting Table | Accuracy: %.2f%% (%d/%d)', ...
    methodName,accPct,nCorrect,nTrials),'Interpreter','none');
end
