%% Sudoku SSVEP - Oz 1-s Sub-Trial Time-Domain Averaging (1-3 s & 1-4 s), Spectrogram, CCA and FBCCA
% Requires EEGLAB and firfilt for original continuous SET files.
% Slices each stimulation onset (0-4 s from Event 11) into four 1-s sub-trials
% (0-1 s, 1-2 s, 2-3 s, 3-4 s), performs two time-domain averages per trial:
%   1) 1-3 s average (sub-trials 1..3)
%   2) 1-4 s average (sub-trials 1..4)
% STFT (0.5 s window, 75% overlap, NFFT = 2*Fs) and FIR filter bank use base MATLAB.
clear; clc; close all;

%% 1. Load the preprocessed EEGLAB SET file and extract 0-4 s (four 1-s sub-trials)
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
subTrialSec = 1; % 1 second per sub-trial
numSubTrials = 4; % 4 sub-trials per onset: 0-1, 1-2, 2-3, 3-4 s
extractWindow = [0, subTrialSec*numSubTrials]; % [0 4] s from Event 11 (end exclusive)
analysisWindow = [0, subTrialSec]; % Each averaged waveform is 1 s long ([0 1] s)
answerCodes = 201:209;   % Digit 1..9: change only if confirmed by stimulus code
artifactLimitUV = 100;   % Oz peak absolute amplitude limit (uV)

assert(numel(answerCodes)==9 && numel(unique(answerCodes))==9, ...
    'answerCodes must contain nine distinct verified hardware codes.');
assert(isscalar(artifactLimitUV) && artifactLimitUV>0, ...
    'artifactLimitUV must be positive.');

% Use the labels stored by Sudoku_SSVEP_Preprocessing_4p5sec.m (or compatible preprocessing).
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

    % Make sure artifact rejection covered at least the 0-4 s extraction window
    % (accepts existing [0 4.5] preprocessed SET files as well as [0 4] SET files).
    assert(isfield(info,'analysisWindow') && numel(info.analysisWindow)==2 && ...
        double(info.analysisWindow(1))<=extractWindow(1) && ...
        double(info.analysisWindow(2))>=extractWindow(2), ...
        'Preprocessed SET analysisWindow must cover at least 0-4 s. Re-run preprocessing on continuous EEG.');

    subLen = round(subTrialSec*Fs);
    N = numSubTrials*subLen;
    i0 = round((extractWindow(1)-EEG.xmin)*Fs)+1;
    idx = i0:(i0+N-1);
    assert(idx(1)>=1 && idx(end)<=EEG.pnts, ...
        'The SET epochs do not contain the 0-4 s extraction window.');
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
    N = numSubTrials*subLen;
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

        % Verify that the complete requested 4 s (four 1-s sub-trials) is available BEFORE Event 20.
        i0 = round(lat(a)+extractWindow(1)*Fs);
        idx = i0:(i0+N-1);
        if idx(1)<1 || idx(end)>EEG.pnts || idx(end)>=lat(b)
            reason(j) = "Incomplete 4 s stimulation window";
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
        xOzSubs = reshape(xOz,subLen,numSubTrials);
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
assert(abs(subLen/Fs - subTrialSec)<1e-6, ...
    'Sampling rate must yield an exact integer number of samples per 1-s sub-trial.');
assert(numel(freq)==9 && all(isfinite(freq)) && all(freq>0) && ...
    numel(unique(freq))==9, 'Expected nine distinct positive target frequencies.');
assert(2*max(freq)<Fs/2,'Sampling rate is too low for two reference harmonics.');

%% 2. Find Oz channel and slice each onset into four 1-s sub-trials
wanted = {'Oz'};
[found, ch] = ismember(lower(string(wanted)), ...
    lower(strtrim(string(chanLabels))));
if ~all(found)
    warning('Missing channels: %s', strjoin(wanted(~found), ', '));
end
ch = ch(found);
channelNames = wanted(found);
assert(~isempty(ch), 'Oz channel not found. Check chanLabels.');

% Reshape 0-4 s Oz data into four consecutive 1-s sub-trials per onset event:
%   OzSubTrials(:, 1, i): 0-1 s (Sub-trial 1)
%   OzSubTrials(:, 2, i): 1-2 s (Sub-trial 2)
%   OzSubTrials(:, 3, i): 2-3 s (Sub-trial 3)
%   OzSubTrials(:, 4, i): 3-4 s (Sub-trial 4)
OzSubTrials = reshape(double(X(ch,:,:)),subLen,numSubTrials,numOnsetTrials);
assert(all(isfinite(OzSubTrials(:))), 'Non-finite values in Oz data.');
OzSubTrials = OzSubTrials - mean(OzSubTrials,1); % Remove DC per 1-s sub-trial
fprintf('Sliced %d retained onset trials into %d x 1-s sub-trials (%d total 1-s segments, %d samples/segment).\n', ...
    numOnsetTrials,numSubTrials,numSubTrials*numOnsetTrials,subLen);

outDir = fullfile(path,'SSVEP_Oz_NoToolbox');
if ~isfolder(outDir), mkdir(outDir); end

% Define the two time-domain averaging conditions across the 1-s sub-trials:
%   1) 1-3 s average: sub-trials 1..3 (0-1 s, 1-2 s, 2-3 s)
%   2) 1-4 s average: sub-trials 1..4 (0-1 s, 1-2 s, 2-3 s, 3-4 s)
conditions = struct( ...
    'tag',       {'Avg1to3sec', 'Avg1to4sec'}, ...
    'label',     {'1-3 s Average (Sub-trials 1-3)', '1-4 s Average (Sub-trials 1-4)'}, ...
    'shortName', {'1-3s Avg', '1-4s Avg'}, ...
    'subIdx',    {1:3, 1:4});

numConds = numel(conditions);
condCol = strings(numConds,1);
subTrialCol = strings(numConds,1);
nTrialsCol = zeros(numConds,1);
psdAccCol = zeros(numConds,1);
ccaAccCol = zeros(numConds,1);
fbAccCol = zeros(numConds,1);
diffAccCol = zeros(numConds,1);
condOutputs = repmat(struct( ...
    'tag','', 'label','', 'avgSubTrials',[], 'D',[], 'f',[], 'T',[], ...
    'meanPSD',[], 'meanTF',[], 'TFdB',[], 'psdScore',[], 'ccaScore',[], ...
    'fbScore',[], 'predPSD',[], 'predCCA',[], 'predFB',[], 'accuracy',[], ...
    'CM',[], 'results',table()), numConds, 1);

for cIdx = 1:numConds
    condTag = conditions(cIdx).tag;
    condLabel = conditions(cIdx).label;
    condShort = conditions(cIdx).shortName;
    avgSubTrials = conditions(cIdx).subIdx;
    figOffset = 40*(cIdx-1);

    fprintf('\n============================================================\n');
    fprintf('Condition %d/%d: %s\n',cIdx,numConds,condLabel);
    fprintf('============================================================\n');

    % Time-domain waveform averaging across selected 1-s sub-trials within each onset trial.
    % Target frequencies (8-16 Hz) are integers, so phase aligns across every 1-s block.
    D = reshape(mean(OzSubTrials(:,avgSubTrials,:),2),subLen,numOnsetTrials);
    D = D - mean(D,1); % Remove residual DC per averaged 1-s trial

    %% 3. Spectrogram: PSD of Oz for every averaged 1-s trial
    % 0.5 s Hamming window, 75% overlap, NFFT zero-padded to 2*Fs (0.5 Hz bin spacing).
    window = round(0.5*Fs); % 125 samples at Fs = 250 Hz
    noverlap = round(0.75*window); % 94 samples at Fs = 250 Hz (~0.124 s hop)
    nfft = max(window,round(2*Fs)); % 500 points at Fs = 250 Hz (0.5 Hz frequency grid)
    assert(size(D,1)>=window,'Analysis data are shorter than the window.');
    win = 0.54 - 0.46*cos(2*pi*(0:window-1)'/window);
    for k = 1:numOnsetTrials
        [f,T,p] = localSpectrogramPSD(D(:,k),win,noverlap,nfft,Fs);
        if k==1
            P = zeros(size(p,1),size(p,2),numOnsetTrials);
        end
        P(:,:,k) = p; % Frequency x time x trial (uV^2/Hz)
    end
    T = T + analysisWindow(1); % Seconds within 1-s averaged trial [0, 1]
    fprintf('Fs = %.2f Hz, Trial = %.2f s, Window = %d, Overlap = %d, NFFT = %d\n', ...
        Fs,subTrialSec,window,noverlap,nfft);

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
        'Position',[80+figOffset 80 1200 800]);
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
    title(tl1,sprintf('Oz - Mean PSD from Spectrogram (0.5 s window) | %s',condLabel));

    %% 6. Draw nine time-frequency maps (common dB scale)
    % Convert only AFTER averaging the linear PSD.
    TFdB = nan(size(meanTF));
    TFdB(:,:,valid) = 10*log10(max(meanTF(:,:,valid),realmin('double')));
    showValues = TFdB(band,:,valid);
    cl = [min(showValues(:)) max(showValues(:))];
    if cl(1)==cl(2), cl = cl+[-1 1]; end
    fig2 = figure('Color','w','Name',sprintf('Oz Spectrogram (%s)',condShort), ...
        'Position',[100+figOffset 70 1200 800]);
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
    xlabel(tl2,'Time within averaged 1-s trial (s)');
    ylabel(tl2,'Frequency (Hz)');
    title(tl2,sprintf('Oz - Mean Spectrogram (0.5 s window) | %s',condLabel));

    %% 7. Save spectrogram figures and numerical data
    exportgraphics(fig1,fullfile(outDir,sprintf('SSVEP_Oz_PSD_%s_0p5secWin.png',condTag)),'Resolution',300);
    exportgraphics(fig2,fullfile(outDir,sprintf('SSVEP_Oz_Spectrogram_%s_0p5secWin.png',condTag)),'Resolution',300);
    save(fullfile(outDir,sprintf('SSVEP_Oz_Spectrogram_%s_0p5secWin.mat',condTag)), ...
        'P','D','OzSubTrials','avgSubTrials','condLabel','meanPSD','meanTF','TFdB', ...
        'f','T','Y','freq','trialCount','Fs','window','noverlap','nfft', ...
        'channelNames','analysisWindow','extractWindow','subTrialSec','numSubTrials');
    fprintf('Oz spectrogram analysis (%s) saved in %s\n',condShort,outDir);

    %% 8. Oz-only FBCCA, standard CCA and target-bin PSD comparison
    % Offline analysis on the 1-s time-domain averaged trial.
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
    % Filter complete 1-s averaged windows independently with reflected endpoints.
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
        if nx==0, error('Flat Oz signal in averaged trial %d (%s).',i,condShort); end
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
        'Position',[120+figOffset 60 1200 800]);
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
    exportgraphics(fig3,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Scores_%s_0p5secWin.png',condTag)),'Resolution',300);
    exportgraphics(fig4,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Confusion_%s_0p5secWin.png',condTag)),'Resolution',300);
    exportgraphics(fig5,fullfile(outDir,sprintf('SSVEP_Oz_Accuracy_Comparison_%s_0p5secWin.png',condTag)),'Resolution',300);
    writetable(results,fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_Results_%s_0p5secWin.csv',condTag)));
    save(fullfile(outDir,sprintf('SSVEP_Oz_FBCCA_%s_0p5secWin.mat',condTag)), ...
        'Y','freq','Fs','subbands','firOrder','numHarmonics','weights','rho','psdScore', ...
        'ccaScore','fbScore','meanFB','predPSD','predCCA','predFB','accuracy','CM', ...
        'results','analysisWindow','extractWindow','avgSubTrials','condLabel');
    fprintf('FBCCA results (%s) saved in %s\n',condShort,outDir);

    condCol(cIdx) = string(condLabel);
    subTrialCol(cIdx) = string(sprintf('%d-%d (%d-%d s)', ...
        avgSubTrials(1),avgSubTrials(end),avgSubTrials(1)-1,avgSubTrials(end)));
    nTrialsCol(cIdx) = numTrials;
    psdAccCol(cIdx) = accuracy(1);
    ccaAccCol(cIdx) = accuracy(2);
    fbAccCol(cIdx) = accuracy(3);
    diffAccCol(cIdx) = accuracy(3)-accuracy(2);

    condOutputs(cIdx).tag = condTag;
    condOutputs(cIdx).label = condLabel;
    condOutputs(cIdx).avgSubTrials = avgSubTrials;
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

%% 12. Summary accuracy comparison across 1-3 s Avg and 1-4 s Avg
summaryTable = table(condCol,subTrialCol,nTrialsCol,psdAccCol,ccaAccCol,fbAccCol,diffAccCol, ...
    'VariableNames',{'Condition','AveragedSubTrials','NumTrials','PSD_Accuracy_Pct', ...
    'CCA_Accuracy_Pct','FBCCA_Accuracy_Pct','FBCCA_minus_CCA_Pct'});
fprintf('\n================ Summary Comparison ================\n');
disp(summaryTable);
writetable(summaryTable,fullfile(outDir,'SSVEP_Oz_Summary_Avg1to3_vs_Avg1to4.csv'));
fprintf('Summary comparison saved to %s\n',fullfile(outDir,'SSVEP_Oz_Summary_Avg1to3_vs_Avg1to4.csv'));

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
