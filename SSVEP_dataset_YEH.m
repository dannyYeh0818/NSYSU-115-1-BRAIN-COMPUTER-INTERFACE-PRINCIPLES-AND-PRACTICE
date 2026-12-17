%% Sudoku SSVEP - 0.5-s Sub-Trial Slicing, 5 Conditions & 5-Way Majority Voting (Dual Averaging Comparison)
% Slices each 0-4.5 s trial into nine 0.5-s sub-trials and compares TWO averaging methods:
%   Mode A (ScorePowerAvg)   : Compute PSD, CCA & FBCCA on each 0.5-s sub-trial first (phase-invariant),
%                              then average power/scores across sub-trials (avoids odd-Hz 180-deg cancellation).
%   Mode B (TimeWaveformAvg) : Directly average 0.5-s EEG waveforms in the time domain, then run PSD, CCA & FBCCA.
%
% Both modes evaluate 5 conditions + 5-condition Majority Vote (tie -> sum of 5 scores):
%   Cond 1: 3.0 s average (first 6 x 0.5-s sub-trials: 0-3.0 s)
%   Cond 2: 3.5 s average (first 7 x 0.5-s sub-trials: 0-3.5 s)
%   Cond 3: 4.0 s average (first 8 x 0.5-s sub-trials: 0-4.0 s)
%   Cond 4: 4.5 s average (all   9 x 0.5-s sub-trials: 0-4.5 s)
%   Cond 5: No average    (original un-sliced 0-4.5 s trial directly)
%
% Decoder: Multi-channel occipital/parieto-occipital spatial filtering + 3 subbands [6 40; 14 40; 22 40] Hz
%          + 2-harmonic joint orthonormal basis (base MATLAB only, no Signal Processing / Stats Toolbox).
clear; clc; close all;

%% 1. Load the preprocessed EEGLAB SET file (0-4.5 s -> nine 0.5-s sub-trials)
if exist('pop_loadset','file') ~= 2
    eeglab;
end
[file, path] = uigetfile('*.set', 'Select Sudoku_SSVEP_preprocessed.set');
if isequal(file,0), return; end
EEG = pop_loadset('filename',file,'filepath',path);
EEG = eeg_checkset(EEG);
Fs = EEG.srate;
chanLabels = {EEG.chanlocs.labels};
freq = [9 10 11 12 13 14 15 16 17]; % Digit 1..9 -> 9..17 Hz (1-to-1 ascending, zero 2f overlap)
overridePreprocessedFreq = true;    % Ignore legacy freq stored inside preprocessed .set metadata
fullWindow = [0 4.5];              % 4.5 s from Event 11 (end exclusive)
subTrialSec = 0.5;                 % 0.5 second per sliced sub-trial
numSubTrials = 9;                  % 9 x 0.5-s sub-trials covering 0-4.5 s
answerCodes = 201:209;             % Digit 1..9 hardware answer codes
artifactLimitUV = 100;             % Oz peak absolute amplitude limit (uV)
showPerConditionFigures = false;   % false = export all 50 condition PNGs silently & show Voting + Comparison figures

assert(abs(numSubTrials*subTrialSec - diff(fullWindow))<1e-9, ...
    'numSubTrials * subTrialSec must equal fullWindow duration (4.5 s).');
assert(numel(answerCodes)==9 && numel(unique(answerCodes))==9, ...
    'answerCodes must contain nine distinct verified hardware codes.');
assert(isscalar(artifactLimitUV) && artifactLimitUV>0, ...
    'artifactLimitUV must be positive.');

% Use the labels stored by Sudoku_SSVEP_Preprocessing_4p5sec.m.
if isfield(EEG,'etc') && isfield(EEG.etc,'sudoku') && ...
        isfield(EEG.etc.sudoku,'labels')
    info = EEG.etc.sudoku;
    if isfield(info,'freq')
        storedFreq = double(info.freq(:))';
        if ~logical(overridePreprocessedFreq)
            freq = storedFreq;
        elseif ~isequal(storedFreq, freq)
            fprintf('Note: Ignoring legacy SET metadata freq [%s] Hz; enforcing configured freq [%s] Hz.\n', ...
                num2str(storedFreq), num2str(freq));
        end
    end
    labels = info.labels;
    Y = double(labels.AnswerNum(:));
    answerEvent = 200+Y;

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

    assert(isfield(info,'analysisWindow') && ...
        isequal(double(info.analysisWindow(:))', fullWindow), ...
        'Re-run Sudoku_SSVEP_Preprocessing_4p5sec.m on continuous EEG first.');

    subLen = round(subTrialSec*Fs);
    N = numSubTrials*subLen;
    i0 = round((fullWindow(1)-EEG.xmin)*Fs)+1;
    idx = i0:(i0+N-1);
    assert(idx(1)>=1 && idx(end)<=EEG.pnts, ...
        'The SET epochs do not contain the 0-4.5 s analysis window.');
    X = EEG.data(:,idx,:);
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
    N = numSubTrials*subLen;
    X = zeros(EEG.nbchan,N,0,'single');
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
        xOzSubs = reshape(xOz,subLen,numSubTrials);
        if norm(xOz-mean(xOz))==0 || any(sqrt(sum((xOzSubs-mean(xOzSubs,1)).^2,1))==0)
            reason(j) = "Flat Oz signal";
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
assert(size(X,2)==numSubTrials*subLen && abs(subLen/Fs - subTrialSec)<1e-6, ...
    'Sampling rate must yield an exact integer number of samples per 0.5-s sub-trial.');
assert(numel(freq)==9 && all(isfinite(freq)) && all(freq>0) && ...
    numel(unique(freq))==9, 'Expected nine distinct positive target frequencies.');
assert(Fs/2>40 && 2*max(freq)<Fs/2,'FBCCA requires Fs > 80 Hz and 2*max(freq) < Fs/2.');

%% 2. Select Oz (for PSD/Spectrogram) and multi-channel visual pool (for CCA/FBCCA)
cleanLabels = lower(strtrim(string(chanLabels)));
[~, ozCh] = ismember("oz", cleanLabels);
assert(ozCh>0, 'Oz channel not found. Check chanLabels.');
channelNames = {'Oz'};

occipitalPool = {'O1','Oz','O2','PO7','PO3','POz','PO4','PO8','Pz'};
[poolFound, poolIdx] = ismember(lower(string(occipitalPool)), cleanLabels);
candCh = poolIdx(poolFound);
candNames = occipitalPool(poolFound);

fullLen = size(X,2);
keepMask = false(size(candCh));
for c = 1:numel(candCh)
    chData = reshape(double(X(candCh(c),:,:)), fullLen, numOnsetTrials);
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

% Prepare full 0-4.5 s signals and nine 0.5-s sub-trials
OzFull = reshape(double(X(ozCh,:,:)), fullLen, numOnsetTrials);
assert(all(isfinite(OzFull(:))), 'Non-finite values in Oz data.');
OzSubTrials = reshape(OzFull, subLen, numSubTrials, numOnsetTrials);
OzSubTrials = OzSubTrials - mean(OzSubTrials, 1);

XccaFull = permute(double(X(ccaCh,:,:)), [2 1 3]); % fullLen x numCcaCh x numOnsetTrials
XccaSubTrials = reshape(XccaFull, subLen, numSubTrials, numCcaCh, numOnsetTrials);
XccaSubTrials = XccaSubTrials - mean(XccaSubTrials, 1);

fprintf('Sliced %d onset trials into %d x 0.5-s sub-trials (%d total 0.5-s segments, %d samples/segment).\n', ...
    numOnsetTrials, numSubTrials, numSubTrials*numOnsetTrials, subLen);

baseOutDir = fullfile(path,'SSVEP_Oz_NoToolbox');
if ~isfolder(baseOutDir), mkdir(baseOutDir); end

%% 3. Define the 5 Conditions & 2 Averaging Modes (Score/Power Avg vs Time-Domain Waveform Avg)
% Decoder settings: Original 3 subbands [6 40; 14 40; 22 40] + 2 harmonics joint orthonormal QR basis
subbands = [6 40; 14 40; 22 40];
numHarmonics = 2;
numBands = size(subbands,1);
weights = (1:numBands).^(-1.25) + 0.25;

conditions = struct( ...
    'tag',        {'Cond1_Avg3p0s_6x0p5s', 'Cond2_Avg3p5s_7x0p5s', 'Cond3_Avg4p0s_8x0p5s', 'Cond4_Avg4p5s_9x0p5s', 'Cond5_NoAvg4p5s_Direct'}, ...
    'label',      {'Cond 1: 3.0 s Avg (6x0.5 s)', 'Cond 2: 3.5 s Avg (7x0.5 s)', 'Cond 3: 4.0 s Avg (8x0.5 s)', 'Cond 4: 4.5 s Avg (9x0.5 s)', 'Cond 5: No Avg (Direct 4.5 s)'}, ...
    'shortName',  {'3.0s (6x0.5s)', '3.5s (7x0.5s)', '4.0s (8x0.5s)', '4.5s (9x0.5s)', 'NoAvg (4.5s)'}, ...
    'rowLabel',   {'Cond 1 (3.0s: 6x0.5s Avg)', 'Cond 2 (3.5s: 7x0.5s Avg)', 'Cond 3 (4.0s: 8x0.5s Avg)', 'Cond 4 (4.5s: 9x0.5s Avg)', 'Cond 5 (4.5s: NoAvg Direct)'}, ...
    'isAveraged', {true, true, true, true, false}, ...
    'subIdx',     {1:6, 1:7, 1:8, 1:9, []});

modes = struct( ...
    'id',        {'ScoreAvg', 'WaveformAvg'}, ...
    'folder',    {'ModeA_ScorePowerAvg_0p5s', 'ModeB_TimeWaveformAvg_0p5s'}, ...
    'title',     {'Mode A: Score & Power Avg', 'Mode B: Time-Domain Waveform Avg'}, ...
    'shortTitle',{'ScoreAvg', 'WaveformAvg'});

numConds = numel(conditions);
numModes = numel(modes);
visStates = {'off','on'};
figVisState = visStates{double(logical(showPerConditionFigures))+1};

% Prebuild orthonormal 2-harmonic reference bases for 0.5-s sub-trials and 4.5-s full trials
Qref0p5 = localBuildJointQref(subLen, Fs, freq, numHarmonics);
Qref4p5 = localBuildJointQref(fullLen, Fs, freq, numHarmonics);

modeResults = repmat(struct( ...
    'id','', 'title','', 'outDir','', 'condOutputs',[], ...
    'votePredFB',[], 'votePredCCA',[], 'votePredPSD',[], ...
    'isTieFB',[], 'isTieCCA',[], 'voteAcc',[], ...
    'votingTableFBCCA',table(), 'votingTableCCA',table(), ...
    'summaryTable',table()), numModes, 1);

for mIdx = 1:numModes
    modeId = modes(mIdx).id;
    modeTitle = modes(mIdx).title;
    modeShort = modes(mIdx).shortTitle;
    modeDir = fullfile(baseOutDir, modes(mIdx).folder);
    if ~isfolder(modeDir), mkdir(modeDir); end

    fprintf('\n####################################################################\n');
    fprintf('%s  -->  Output folder: %s\n', modeTitle, modeDir);
    fprintf('####################################################################\n');

    numSummaryRows = numConds + 1; % 5 conditions + 5-condition Majority Vote
    condCol = strings(numSummaryRows,1);
    windowModeCol = strings(numSummaryRows,1);
    nTrialsCol = zeros(numSummaryRows,1);
    psdAccCol = zeros(numSummaryRows,1);
    ccaAccCol = zeros(numSummaryRows,1);
    fbAccCol = zeros(numSummaryRows,1);
    diffAccCol = zeros(numSummaryRows,1);

    condOutputs = repmat(struct( ...
        'tag','', 'label','', 'shortName','', 'avgSubTrials',[], 'analysisWindow',[], ...
        'f',[], 'T',[], 'meanPSD',[], 'meanTF',[], 'TFdB',[], ...
        'psdScore',[], 'ccaScore',[], 'fbScore',[], ...
        'predPSD',[], 'predCCA',[], 'predFB',[], 'accuracy',[], ...
        'CM',[], 'results',table()), numConds, 1);

    for cIdx = 1:numConds
        condTag = conditions(cIdx).tag;
        condLabel = conditions(cIdx).label;
        condShort = conditions(cIdx).shortName;
        avgSubTrials = conditions(cIdx).subIdx;
        isAvgCond = conditions(cIdx).isAveraged;
        Ksub = numel(avgSubTrials);

        fprintf('\n------------------------------------------------------------\n');
        fprintf('[%s] %s (%d/%d)\n', modeShort, condLabel, cIdx, numConds);
        fprintf('------------------------------------------------------------\n');

        if ~isAvgCond
            %% Condition 5 (Both Modes): Direct un-sliced 0-4.5 s full trial
            analysisWindow = fullWindow;
            timeAxisLabel = 'Time from stimulation onset (s)';
            stftWinSec = 2.0;
            window = round(stftWinSec*Fs);
            noverlap = round(0.75*window);
            nfft = max(window, round(2*Fs));
            D = OzFull - mean(OzFull,1);
            win = 0.54 - 0.46*cos(2*pi*(0:window-1)'/window);
            for tr = 1:numOnsetTrials
                [f,T,p] = localSpectrogramPSD(D(:,tr), win, noverlap, nfft, Fs);
                if tr==1
                    P = zeros(size(p,1), size(p,2), numOnsetTrials);
                end
                P(:,:,tr) = p;
            end
            T = T + analysisWindow(1);

            Xcond = XccaFull - mean(XccaFull,1);
            firOrder = 2*min(round(Fs/2), floor((fullLen-1)/2));
            [psdScore, ccaScore, fbScore, rho] = localDecodeMultiChannelFBCCA( ...
                Xcond, P, f, freq, Qref4p5, subbands, weights, firOrder, Fs);
            procDesc = sprintf('Direct 0-4.5 s (%d ch, no averaging)', numCcaCh);

        elseif strcmp(modeId, 'ScoreAvg')
            %% Mode A (Conditions 1-4): Score & Power Averaging across K x 0.5-s sub-trials
            % Phase-invariant: each 0.5-s sub-trial is transformed & scored independently, then averaged.
            spanSec = Ksub * subTrialSec;
            analysisWindow = [0, spanSec];
            timeAxisLabel = 'Time from stimulation onset across 0.5-s sub-trials (s)';
            stftWinSec = subTrialSec; % 0.5-s Hamming window per sub-trial
            window = subLen;
            noverlap = 0;
            nfft = max(window, round(2*Fs)); % 0.5 Hz grid
            win = 0.54 - 0.46*cos(2*pi*(0:window-1)'/window);

            % P(:, s, tr) is the PSD of 0.5-s sub-trial s (s = 1..Ksub) in trial tr
            Nf = floor(nfft/2) + 1;
            f = (0:Nf-1)' * Fs / nfft;
            T = ((0:Ksub-1) + 0.5) * subTrialSec;
            P = zeros(Nf, Ksub, numOnsetTrials);
            for tr = 1:numOnsetTrials
                for sIdx = 1:Ksub
                    s = avgSubTrials(sIdx);
                    [~,~,pSub] = localSpectrogramPSD(OzSubTrials(:,s,tr), win, 0, nfft, Fs);
                    P(:,sIdx,tr) = pSub(:,1);
                end
            end

            % Filter strictly within [0, Ksub*0.5] s (no samples beyond Ksub*0.5 s touched),
            % then slice into Ksub x 0.5-s blocks and average CCA/FBCCA scores across blocks.
            spanSamples = Ksub * subLen;
            Xspan = XccaFull(1:spanSamples, :, :);
            Xspan = Xspan - mean(Xspan, 1);
            firOrder = 2*min(round(Fs/2), floor((spanSamples-1)/2));
            Xspan2d = reshape(Xspan, spanSamples, numCcaCh*numOnsetTrials);
            XspanFb = zeros(spanSamples, numCcaCh, numOnsetTrials, numBands);
            for bIdx = 1:numBands
                Y2d = localFIRBandpass(Xspan2d, Fs, subbands(bIdx,:), firOrder);
                XspanFb(:,:,:,bIdx) = reshape(Y2d, spanSamples, numCcaCh, numOnsetTrials);
            end

            ccaSubScores = zeros(numOnsetTrials, 9, Ksub);
            fbSubScores = zeros(numOnsetTrials, 9, Ksub);
            rhoSub = zeros(numOnsetTrials, 9, numBands, Ksub);
            for sIdx = 1:Ksub
                rowsS = (sIdx-1)*subLen + (1:subLen);
                XsubRaw = Xspan(rowsS, :, :);
                XsubRaw = XsubRaw - mean(XsubRaw, 1);
                for tr = 1:numOnsetTrials
                    [UxW, okW] = localOrthonormalSpan(XsubRaw(:,:,tr));
                    if ~okW, error('Zero-rank EEG sub-trial %d in trial %d.', sIdx, tr); end
                    for k = 1:9
                        sv = svd(UxW' * Qref0p5{k});
                        ccaSubScores(tr,k,sIdx) = min(1, sv(1));
                    end
                    for bIdx = 1:numBands
                        XsubB = XspanFb(rowsS, :, tr, bIdx);
                        XsubB = XsubB - mean(XsubB, 1);
                        [UxB, okB] = localOrthonormalSpan(XsubB);
                        if ~okB, continue; end
                        for k = 1:9
                            sv = svd(UxB' * Qref0p5{k});
                            rhoSub(tr,k,bIdx,sIdx) = min(1, sv(1));
                        end
                        fbSubScores(tr,:,sIdx) = fbSubScores(tr,:,sIdx) + ...
                            weights(bIdx) * (rhoSub(tr,:,bIdx,sIdx).^2);
                    end
                end
            end
            ccaScore = mean(ccaSubScores, 3);
            fbScore  = mean(fbSubScores, 3);
            rho      = mean(rhoSub, 4);

            trialPSD = reshape(mean(P,2), numel(f), numOnsetTrials);
            psdScore = zeros(numOnsetTrials, 9);
            for k = 1:9
                [~,bin] = min(abs(f-freq(k)));
                psdScore(:,k) = trialPSD(bin,:)';
            end
            D = OzFull(1:spanSamples, :);
            procDesc = sprintf('Score/Power avg of %d x 0.5 s (0-%.1f s)', Ksub, spanSec);

        else
            %% Mode B (Conditions 1-4): Time-Domain Waveform Averaging across K x 0.5-s sub-trials
            % Directly averages K x 0.5-s waveforms into one 0.5-s waveform (note: odd Hz alternate phase).
            spanSec = Ksub * subTrialSec;
            analysisWindow = [0, subTrialSec]; % Averaged waveform duration is 0.5 s
            timeAxisLabel = 'Time within averaged 0.5-s trial (s)';
            D = reshape(mean(OzSubTrials(:,avgSubTrials,:),2), subLen, numOnsetTrials);
            D = D - mean(D,1);

            stftWinSec = 0.4; % 0.4-s Hamming window (90% overlap) fits inside 0.5-s averaged trial
            window = round(stftWinSec*Fs);
            noverlap = round(0.90*window);
            nfft = max(window, round(2*Fs)); % 0.5 Hz grid
            win = 0.54 - 0.46*cos(2*pi*(0:window-1)'/window);
            for tr = 1:numOnsetTrials
                [f,T,p] = localSpectrogramPSD(D(:,tr), win, noverlap, nfft, Fs);
                if tr==1
                    P = zeros(size(p,1), size(p,2), numOnsetTrials);
                end
                P(:,:,tr) = p;
            end
            T = T + analysisWindow(1);

            Xcond = reshape(mean(XccaSubTrials(:,avgSubTrials,:,:),2), subLen, numCcaCh, numOnsetTrials);
            Xcond = Xcond - mean(Xcond,1);
            firOrder = 2*min(round(Fs/2), floor((subLen-1)/2)); % 124th-order symmetric FIR on 0.5-s block
            [psdScore, ccaScore, fbScore, rho] = localDecodeMultiChannelFBCCA( ...
                Xcond, P, f, freq, Qref0p5, subbands, weights, firOrder, Fs);
            procDesc = sprintf('Time-waveform avg of %d x 0.5 s -> 0.5 s (0-%.1f s)', Ksub, spanSec);
        end

        %% 4. Average PSD in linear power, grouped by target digit
        meanTF = nan(numel(f), numel(T), 9);
        meanPSD = nan(numel(f), 9);
        trialCount = zeros(9,1);
        for k = 1:9
            trials = find(Y==k);
            trialCount(k) = numel(trials);
            if ~isempty(trials)
                meanTF(:,:,k) = mean(P(:,:,trials), 3);
                meanPSD(:,k)  = mean(meanTF(:,:,k), 2);
            end
        end
        band = f>=1 & f<=min(40,Fs/2);
        valid = trialCount>0;
        commonMax = max(1.05*max(meanPSD(band,valid),[],'all'), eps);

        %% 5. Draw & export Oz PSD and Oz Spectrogram
        fileStem = sprintf('%s_%s', modeId, condTag);
        fig1 = figure('Visible',figVisState,'Color','w', ...
            'Name',sprintf('Oz PSD (%s - %s)',modeShort,condShort),'Position',[80 80 1200 800]);
        tl1 = tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
        for k = 1:9
            ax = nexttile(tl1); hold(ax,'on');
            if valid(k)
                plot(ax,f,meanPSD(:,k),'LineWidth',1.4,'Color',[0 0.447 0.741]);
            else
                text(ax,0.5,0.5,'No retained trials','Units','normalized','HorizontalAlignment','center');
            end
            xline(ax,freq(k),'r--','LineWidth',1.3);
            xlim(ax,[1 min(40,Fs/2)]); ylim(ax,[0 commonMax]); grid(ax,'on');
            title(ax,sprintf('Digit %d | %g Hz | n=%d',k,freq(k),trialCount(k)));
        end
        xlabel(tl1,'Frequency (Hz)'); ylabel(tl1,'PSD (\muV^2/Hz)');
        title(tl1,sprintf('Oz PSD (%g s win) | %s | %s',stftWinSec,modeShort,condLabel));
        localSafeExport(fig1, fullfile(modeDir,sprintf('SSVEP_Oz_PSD_%s.png',fileStem)), 300, ~showPerConditionFigures);

        TFdB = nan(size(meanTF));
        TFdB(:,:,valid) = 10*log10(max(meanTF(:,:,valid),realmin('double')));
        showValues = TFdB(band,:,valid);
        cl = [min(showValues(:)) max(showValues(:))];
        if cl(1)==cl(2), cl = cl+[-1 1]; end
        fig2 = figure('Visible',figVisState,'Color','w', ...
            'Name',sprintf('Oz Spectrogram (%s - %s)',modeShort,condShort),'Position',[100 70 1200 800]);
        tl2 = tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
        colormap(fig2,turbo(256));
        for k = 1:9
            ax = nexttile(tl2); hold(ax,'on');
            if valid(k)
                imagesc(ax,T,f(band),TFdB(band,:,k));
            else
                text(ax,0.5,0.5,'No retained trials','Units','normalized','HorizontalAlignment','center');
            end
            axis(ax,'xy');
            yline(ax,freq(k),'w--','LineWidth',1.3);
            xlim(ax,analysisWindow); ylim(ax,[1 min(40,Fs/2)]); caxis(ax,cl);
            title(ax,sprintf('Digit %d | %g Hz | n=%d',k,freq(k),trialCount(k)));
        end
        cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'PSD (dB re 1 \muV^2/Hz)';
        xlabel(tl2,timeAxisLabel); ylabel(tl2,'Frequency (Hz)');
        title(tl2,sprintf('Oz Spectrogram (%g s win) | %s | %s',stftWinSec,modeShort,condLabel));
        localSafeExport(fig2, fullfile(modeDir,sprintf('SSVEP_Oz_Spectrogram_%s.png',fileStem)), 300, ~showPerConditionFigures);

        save(fullfile(modeDir,sprintf('SSVEP_Oz_Spectrogram_%s.mat',fileStem)), ...
            'P','D','avgSubTrials','modeId','condLabel','meanPSD','meanTF','TFdB', ...
            'f','T','Y','freq','trialCount','Fs','window','noverlap','nfft', ...
            'channelNames','ccaChanNames','analysisWindow','fullWindow','subTrialSec','numSubTrials');

        %% 6. Predictions, results table & FBCCA figures
        numTrials = numOnsetTrials;
        [~,predPSD] = max(psdScore,[],2);
        [~,predCCA] = max(ccaScore,[],2);
        [~,predFB]  = max(fbScore,[],2);
        correctCounts = [sum(predPSD==Y), sum(predCCA==Y), sum(predFB==Y)];
        accuracy = 100*correctCounts/numTrials;
        methods = {'PSD target bins','CCA','FBCCA'};
        for m = 1:3
            fprintf('%s (%s | %s): %.2f%% (%d/%d)\n', methods{m}, modeShort, condShort, ...
                accuracy(m), correctCounts(m), numTrials);
        end

        trueHz = reshape(freq(Y),[],1);
        ccaHz  = reshape(freq(predCCA),[],1);
        fbHz   = reshape(freq(predFB),[],1);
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

        meanFB = nan(9,9);
        for k = 1:9
            if any(Y==k), meanFB(k,:) = mean(fbScore(Y==k,:),1); end
        end
        fig3 = figure('Visible',figVisState,'Color','w', ...
            'Name',sprintf('Oz FBCCA scores (%s - %s)',modeShort,condShort),'Position',[120 60 1200 800]);
        tl3 = tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
        scoreMax = max(1.05*max(fbScore(:)),eps);
        for k = 1:9
            ax = nexttile(tl3); hold(ax,'on');
            if any(Y==k)
                b = bar(ax,1:9,meanFB(k,:),'FaceColor','flat');
                b.CData = repmat([0 0.447 0.741],9,1);
                b.CData(k,:) = [0.85 0.325 0.098];
            else
                text(ax,0.5,0.5,'No retained trials','Units','normalized','HorizontalAlignment','center');
            end
            xlim(ax,[0.5 9.5]); ylim(ax,[0 scoreMax]);
            xticks(ax,1:9); xticklabels(ax,string(freq)); grid(ax,'on');
            title(ax,sprintf('Digit %d | %g Hz | n=%d',k,freq(k),sum(Y==k)));
        end
        xlabel(tl3,'Candidate frequency (Hz), in digit order');
        ylabel(tl3,'Weighted squared CCA score');
        title(tl3,sprintf('FBCCA (%s) | %s | %s',strjoin(ccaChanNames,'+'),modeShort,condLabel));
        localSafeExport(fig3, fullfile(modeDir,sprintf('SSVEP_Oz_FBCCA_Scores_%s.png',fileStem)), 300, ~showPerConditionFigures);

        CM = accumarray([Y predFB],1,[9 9]);
        fig4 = figure('Visible',figVisState,'Color','w', ...
            'Name',sprintf('Oz FBCCA confusion matrix (%s - %s)',modeShort,condShort));
        ax = axes('Parent',fig4);
        imagesc(ax,CM); axis(ax,'square'); colormap(ax,parula(256)); colorbar(ax);
        caxis(ax,[0 max(1,max(CM(:)))]);
        xticks(ax,1:9); yticks(ax,1:9);
        classText = arrayfun(@(d,fHz) sprintf('%d (%g Hz)',d,fHz),1:9,reshape(freq,1,[]),'UniformOutput',false);
        xticklabels(ax,classText); yticklabels(ax,classText); xtickangle(ax,45);
        xlabel(ax,'Predicted digit'); ylabel(ax,'True digit');
        title(ax,sprintf('FBCCA (%s | %s) | Acc %.1f%% | n=%d',modeShort,condShort,accuracy(3),numTrials));
        for r=1:9
            for c=1:9
                text(ax,c,r,num2str(CM(r,c)),'HorizontalAlignment','center', ...
                    'Color','k','BackgroundColor','w','Margin',1);
            end
        end
        localSafeExport(fig4, fullfile(modeDir,sprintf('SSVEP_Oz_FBCCA_Confusion_%s.png',fileStem)), 300, ~showPerConditionFigures);

        fig5 = figure('Visible',figVisState,'Color','w', ...
            'Name',sprintf('Oz decoding accuracy (%s - %s)',modeShort,condShort));
        ax = axes('Parent',fig5);
        bar(ax,1:3,accuracy); ylim(ax,[0 110]); xticks(ax,1:3);
        xticklabels(ax,methods); ylabel(ax,'Accuracy (%)'); grid(ax,'on');
        yline(ax,100/9,'--','Uniform chance (1/9)');
        for k=1:3
            text(ax,k,accuracy(k)+2,sprintf('%.1f%%',accuracy(k)),'HorizontalAlignment','center');
        end
        title(ax,sprintf('Classification (%s | %s) | n=%d',modeShort,condShort,numTrials));
        localSafeExport(fig5, fullfile(modeDir,sprintf('SSVEP_Oz_Accuracy_Comparison_%s.png',fileStem)), 300, ~showPerConditionFigures);

        writetable(results, fullfile(modeDir,sprintf('SSVEP_Oz_FBCCA_Results_%s.csv',fileStem)));
        save(fullfile(modeDir,sprintf('SSVEP_Oz_FBCCA_%s.mat',fileStem)), ...
            'Y','freq','Fs','ccaChanNames','subbands','firOrder','numHarmonics','weights', ...
            'rho','psdScore','ccaScore','fbScore','meanFB','predPSD','predCCA','predFB', ...
            'accuracy','CM','results','analysisWindow','fullWindow','avgSubTrials','modeId','condLabel');

        condCol(cIdx) = string(condLabel);
        windowModeCol(cIdx) = string(procDesc);
        nTrialsCol(cIdx) = numTrials;
        psdAccCol(cIdx) = accuracy(1);
        ccaAccCol(cIdx) = accuracy(2);
        fbAccCol(cIdx) = accuracy(3);
        diffAccCol(cIdx) = accuracy(3) - accuracy(2);

        condOutputs(cIdx).tag = condTag;
        condOutputs(cIdx).label = condLabel;
        condOutputs(cIdx).shortName = condShort;
        condOutputs(cIdx).avgSubTrials = avgSubTrials;
        condOutputs(cIdx).analysisWindow = analysisWindow;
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

    %% 7. 5-Condition Majority Voting (Cond 1..5 -> Output; ties broken by sum of 5 scores)
    predMatFB  = [condOutputs(1).predFB,  condOutputs(2).predFB,  condOutputs(3).predFB,  condOutputs(4).predFB,  condOutputs(5).predFB];
    predMatCCA = [condOutputs(1).predCCA, condOutputs(2).predCCA, condOutputs(3).predCCA, condOutputs(4).predCCA, condOutputs(5).predCCA];
    predMatPSD = [condOutputs(1).predPSD, condOutputs(2).predPSD, condOutputs(3).predPSD, condOutputs(4).predPSD, condOutputs(5).predPSD];

    [votePredFB,  isTieFB,  voteCountsFB,  sumScoreFB]  = localMajorityVoteN(predMatFB,  {condOutputs.fbScore});
    [votePredCCA, isTieCCA, voteCountsCCA, sumScoreCCA] = localMajorityVoteN(predMatCCA, {condOutputs.ccaScore});
    [votePredPSD, isTiePSD, ~,             ~]           = localMajorityVoteN(predMatPSD, {condOutputs.psdScore});

    voteAcc = 100*[mean(votePredPSD==Y), mean(votePredCCA==Y), mean(votePredFB==Y)];
    condCol(numSummaryRows) = "Majority Vote (Cond 1-5)";
    windowModeCol(numSummaryRows) = "5-condition majority vote (tie -> sum of 5 scores)";
    nTrialsCol(numSummaryRows) = numOnsetTrials;
    psdAccCol(numSummaryRows) = voteAcc(1);
    ccaAccCol(numSummaryRows) = voteAcc(2);
    fbAccCol(numSummaryRows) = voteAcc(3);
    diffAccCol(numSummaryRows) = voteAcc(3) - voteAcc(2);

    voteRowLabels = [ {conditions.rowLabel}, {'Output'} ];
    trialVarNames = arrayfun(@(q) sprintf('Trial_%d',q), 1:numOnsetTrials, 'UniformOutput', false);
    trialColLabels = arrayfun(@(q) sprintf('%d',q), 1:numOnsetTrials, 'UniformOutput', false);

    voteMatrixFB  = [predMatFB';  votePredFB(:)'];
    voteMatrixCCA = [predMatCCA'; votePredCCA(:)'];
    votingTableFBCCA = array2table(voteMatrixFB,  'RowNames', voteRowLabels, 'VariableNames', trialVarNames);
    votingTableCCA   = array2table(voteMatrixCCA, 'RowNames', voteRowLabels, 'VariableNames', trialVarNames);

    fprintf('\n================ [%s] FBCCA 5-Condition Voting Table ================\n', modeTitle);
    disp(votingTableFBCCA);
    fprintf('[%s] FBCCA Majority Vote Accuracy: %.2f%% (%d/%d) | Ties broken by score sum: %d\n', ...
        modeShort, voteAcc(3), sum(votePredFB==Y), numOnsetTrials, sum(isTieFB));

    fprintf('\n================ [%s] CCA 5-Condition Voting Table ================\n', modeTitle);
    disp(votingTableCCA);
    fprintf('[%s] CCA   Majority Vote Accuracy: %.2f%% (%d/%d) | Ties broken by score sum: %d\n', ...
        modeShort, voteAcc(2), sum(votePredCCA==Y), numOnsetTrials, sum(isTieCCA));

    figVoteW = min(1850, max(1000, 320 + 26*numOnsetTrials));
    xShift = 35*(mIdx-1);
    figVoteFB = localDrawVotingTableFigure(voteMatrixFB, voteRowLabels, trialColLabels, ...
        sprintf('%s - FBCCA', modeShort), voteAcc(3), sum(votePredFB==Y), numOnsetTrials, [30+xShift 460 figVoteW 380]);
    localSafeExport(figVoteFB, fullfile(modeDir,sprintf('SSVEP_FBCCA_Voting_Table_%s.png',modeId)), 300, false);

    figVoteCCA = localDrawVotingTableFigure(voteMatrixCCA, voteRowLabels, trialColLabels, ...
        sprintf('%s - CCA', modeShort), voteAcc(2), sum(votePredCCA==Y), numOnsetTrials, [30+xShift 60 figVoteW 380]);
    localSafeExport(figVoteCCA, fullfile(modeDir,sprintf('SSVEP_CCA_Voting_Table_%s.png',modeId)), 300, false);

    writetable(votingTableFBCCA, fullfile(modeDir,sprintf('SSVEP_FBCCA_Voting_Table_%s.csv',modeId)), 'WriteRowNames', true);
    writetable(votingTableCCA,   fullfile(modeDir,sprintf('SSVEP_CCA_Voting_Table_%s.csv',modeId)),   'WriteRowNames', true);

    summaryTable = table(condCol,windowModeCol,nTrialsCol,psdAccCol,ccaAccCol,fbAccCol,diffAccCol, ...
        'VariableNames',{'Condition','WindowProcessing','NumTrials','PSD_Accuracy_Pct', ...
        'CCA_Accuracy_Pct','FBCCA_Accuracy_Pct','FBCCA_minus_CCA_Pct'});
    fprintf('\n================ [%s] 5-Condition + Voting Summary ================\n', modeTitle);
    disp(summaryTable);
    writetable(summaryTable, fullfile(modeDir,sprintf('SSVEP_Summary_5Conditions_%s.csv',modeId)));

    save(fullfile(modeDir,sprintf('SSVEP_Voting_Results_%s.mat',modeId)), ...
        'votingTableFBCCA','votingTableCCA','voteMatrixFB','voteMatrixCCA', ...
        'votePredFB','votePredCCA','votePredPSD','isTieFB','isTieCCA','isTiePSD', ...
        'voteCountsFB','voteCountsCCA','sumScoreFB','sumScoreCCA','voteAcc', ...
        'summaryTable','ccaChanNames','Y','freq');

    modeResults(mIdx).id = modeId;
    modeResults(mIdx).title = modeTitle;
    modeResults(mIdx).outDir = modeDir;
    modeResults(mIdx).condOutputs = condOutputs;
    modeResults(mIdx).votePredFB = votePredFB;
    modeResults(mIdx).votePredCCA = votePredCCA;
    modeResults(mIdx).votePredPSD = votePredPSD;
    modeResults(mIdx).isTieFB = isTieFB;
    modeResults(mIdx).isTieCCA = isTieCCA;
    modeResults(mIdx).voteAcc = voteAcc;
    modeResults(mIdx).votingTableFBCCA = votingTableFBCCA;
    modeResults(mIdx).votingTableCCA = votingTableCCA;
    modeResults(mIdx).summaryTable = summaryTable;
end

%% 8. Grand Side-by-Side Comparison: Mode A (Score/Power Avg) vs Mode B (Time-Waveform Avg)
sumA = modeResults(1).summaryTable;
sumB = modeResults(2).summaryTable;
grandComparisonTable = table( ...
    sumA.Condition, ...
    sumA.NumTrials, ...
    sumA.FBCCA_Accuracy_Pct, ...
    sumB.FBCCA_Accuracy_Pct, ...
    sumA.FBCCA_Accuracy_Pct - sumB.FBCCA_Accuracy_Pct, ...
    sumA.CCA_Accuracy_Pct, ...
    sumB.CCA_Accuracy_Pct, ...
    sumA.PSD_Accuracy_Pct, ...
    sumB.PSD_Accuracy_Pct, ...
    'VariableNames', {'Condition','NumTrials', ...
    'ScoreAvg_FBCCA_Pct','WaveformAvg_FBCCA_Pct','FBCCA_ScoreMinusWave_Pct', ...
    'ScoreAvg_CCA_Pct','WaveformAvg_CCA_Pct', ...
    'ScoreAvg_PSD_Pct','WaveformAvg_PSD_Pct'});

fprintf('\n================================================================================\n');
fprintf('   GRAND COMPARISON: Mode A (Score/Power Avg) vs Mode B (Time-Waveform Avg)\n');
fprintf('   Channels (%d): %s\n', numCcaCh, strjoin(ccaChanNames, ', '));
fprintf('================================================================================\n');
disp(grandComparisonTable);

% Odd-Hz vs Even-Hz diagnostic on Majority Vote FBCCA (dynamically derived from freq)
oddFreqList  = freq(mod(round(freq),2)==1);
evenFreqList = freq(mod(round(freq),2)==0);
isOddHzTrial = mod(round(reshape(freq(Y),[],1)), 2) == 1;
if any(isOddHzTrial) && any(~isOddHzTrial)
    fprintf('Odd-Hz targets (%s Hz, n=%d)  FBCCA Vote Acc -> ScoreAvg: %.2f%% | WaveformAvg: %.2f%%\n', ...
        strjoin(string(oddFreqList),','), sum(isOddHzTrial), ...
        100*mean(modeResults(1).votePredFB(isOddHzTrial)==Y(isOddHzTrial)), ...
        100*mean(modeResults(2).votePredFB(isOddHzTrial)==Y(isOddHzTrial)));
    fprintf('Even-Hz targets (%s Hz, n=%d) FBCCA Vote Acc -> ScoreAvg: %.2f%% | WaveformAvg: %.2f%%\n', ...
        strjoin(string(evenFreqList),','), sum(~isOddHzTrial), ...
        100*mean(modeResults(1).votePredFB(~isOddHzTrial)==Y(~isOddHzTrial)), ...
        100*mean(modeResults(2).votePredFB(~isOddHzTrial)==Y(~isOddHzTrial)));
end

writetable(grandComparisonTable, fullfile(baseOutDir,'SSVEP_Grand_Comparison_ScoreAvg_vs_WaveformAvg.csv'));
save(fullfile(baseOutDir,'SSVEP_Grand_Comparison_ScoreAvg_vs_WaveformAvg.mat'), ...
    'grandComparisonTable','modeResults','ccaChanNames','Y','freq','Fs');

% Visual Grand Comparison Figure (FBCCA & CCA side-by-side grouped bars)
figGrand = figure('Visible','on','Color','w','Name','Grand Comparison: ScoreAvg vs WaveformAvg', ...
    'Position',[120 120 1350 560]);
tlGrand = tiledlayout(figGrand,1,2,'TileSpacing','compact','Padding','compact');
shortCondTicks = {'3.0s (6x0.5)', '3.5s (7x0.5)', '4.0s (8x0.5)', '4.5s (9x0.5)', 'NoAvg (4.5s)', 'Majority Vote'};

axG1 = nexttile(tlGrand); hold(axG1,'on');
bG1 = bar(axG1, 1:6, [sumA.FBCCA_Accuracy_Pct, sumB.FBCCA_Accuracy_Pct]);
bG1(1).FaceColor = [0.00 0.45 0.74];
bG1(2).FaceColor = [0.85 0.33 0.10];
ylim(axG1,[0 112]); xticks(axG1,1:6); xticklabels(axG1,shortCondTicks); xtickangle(axG1,25);
ylabel(axG1,'Accuracy (%)'); grid(axG1,'on');
yline(axG1,100/9,'--','Chance (11.1%)');
legend(axG1,{'Mode A: Score/Power Avg','Mode B: Time-Waveform Avg'},'Location','northwest');
title(axG1,sprintf('FBCCA Accuracy (%s) | n=%d',strjoin(ccaChanNames,'+'),numOnsetTrials));

axG2 = nexttile(tlGrand); hold(axG2,'on');
bG2 = bar(axG2, 1:6, [sumA.CCA_Accuracy_Pct, sumB.CCA_Accuracy_Pct]);
bG2(1).FaceColor = [0.00 0.45 0.74];
bG2(2).FaceColor = [0.85 0.33 0.10];
ylim(axG2,[0 112]); xticks(axG2,1:6); xticklabels(axG2,shortCondTicks); xtickangle(axG2,25);
ylabel(axG2,'Accuracy (%)'); grid(axG2,'on');
yline(axG2,100/9,'--','Chance (11.1%)');
legend(axG2,{'Mode A: Score/Power Avg','Mode B: Time-Waveform Avg'},'Location','northwest');
title(axG2,sprintf('CCA Accuracy (%s) | n=%d',strjoin(ccaChanNames,'+'),numOnsetTrials));

title(tlGrand,'0.5-s Sub-Trial Slicing (5 Conditions + Majority Vote): Score/Power Avg vs Time-Waveform Avg');
localSafeExport(figGrand, fullfile(baseOutDir,'SSVEP_Grand_Comparison_ScoreAvg_vs_WaveformAvg.png'), 300, false);
fprintf('Grand comparison saved to %s\n', baseOutDir);

%% Local functions: base MATLAB only
function Qref = localBuildJointQref(Tlen, Fs, freq, numHarmonics)
t = (0:Tlen-1)' / Fs;
Qref = cell(1,9);
for k = 1:9
    ref = zeros(Tlen, 2*numHarmonics);
    for h = 1:numHarmonics
        ref(:, 2*h-1) = sin(2*pi*h*freq(k)*t);
        ref(:, 2*h)   = cos(2*pi*h*freq(k)*t);
    end
    ref = ref - mean(ref,1);
    [Qref{k}, ~] = qr(ref, 0);
end
end

function [psdScore, ccaScore, fbScore, rho] = localDecodeMultiChannelFBCCA( ...
    Xcond, P, f, freq, Qref, subbands, weights, firOrder, Fs)
[Tlen, numCh, numTrials] = size(Xcond);
numBands = size(subbands,1);
X2d = reshape(Xcond, Tlen, numCh*numTrials);
Xfb = zeros(Tlen, numCh, numTrials, numBands);
for m = 1:numBands
    Y2d = localFIRBandpass(X2d, Fs, subbands(m,:), firOrder);
    Xfb(:,:,:,m) = reshape(Y2d, Tlen, numCh, numTrials);
end

rho = zeros(numTrials, 9, numBands);
ccaScore = zeros(numTrials, 9);
psdScore = zeros(numTrials, 9);
fbScore  = zeros(numTrials, 9);
trialPSD = reshape(mean(P,2), numel(f), numTrials);

for i = 1:numTrials
    [UxW, okW] = localOrthonormalSpan(Xcond(:,:,i));
    if ~okW, error('Zero-rank EEG matrix in trial %d.', i); end
    for k = 1:9
        [~,bin] = min(abs(f-freq(k)));
        psdScore(i,k) = trialPSD(bin,i);
        sv = svd(UxW' * Qref{k});
        ccaScore(i,k) = min(1, sv(1));
    end
    for m = 1:numBands
        Xim = Xfb(:,:,i,m);
        Xim = Xim - mean(Xim,1);
        [UxB, okB] = localOrthonormalSpan(Xim);
        if ~okB, continue; end
        for k = 1:9
            sv = svd(UxB' * Qref{k});
            rho(i,k,m) = min(1, sv(1));
        end
        fbScore(i,:) = fbScore(i,:) + weights(m) * (rho(i,:,m).^2);
    end
end
end

function [Ux, hasRank] = localOrthonormalSpan(X)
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

function [f,T,P] = localSpectrogramPSD(x,w,noverlap,nfft,Fs)
x = double(x(:));
w = double(w(:));
L = numel(w);
hop = L-noverlap;
if hop <= 0, hop = L; end
assert(nfft>=L && numel(x)>=L,'Invalid STFT settings.');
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

function [votePred,isTie,voteCountsAll,totalScore] = localMajorityVoteN(Pmat,scoreCell)
% N-condition majority vote; ties broken by highest N-condition score sum among tied candidates.
[nTrials, nVoters] = size(Pmat);
votePred = zeros(nTrials,1);
isTie = false(nTrials,1);
voteCountsAll = zeros(nTrials,9);
totalScore = zeros(nTrials,9);
for v = 1:nVoters
    totalScore = totalScore + scoreCell{v};
end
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
% Render an R x N visual voting table (rows = Condition 1..K & Output; cols = Trial 1..N).
nRows = size(voteMatrix,1);
figVote = figure('Visible','on','Color','w','Name',sprintf('%s Voting Table',methodName),'Position',figPos);
tlVote = tiledlayout(figVote,1,1,'Padding','compact');
axVote = nexttile(tlVote);
hold(axVote,'on');
axis(axVote,'ij');

for r = 1:nRows
    if r == nRows
        rc = [1.00 0.94 0.84];
    elseif mod(r,2) == 0
        rc = [0.96 0.98 1.00];
    else
        rc = [1.00 1.00 1.00];
    end
    patch(axVote, [0.5, nTrials+0.5, nTrials+0.5, 0.5], ...
        [r-0.5, r-0.5, r+0.5, r+0.5], rc, 'EdgeColor', 'none');
end
for c = 0:nTrials
    line(axVote, [c+0.5, c+0.5], [0.5, nRows+0.5], 'Color', [0.78 0.78 0.78], 'LineWidth', 0.7);
end
for r = 0:nRows
    lw = 0.8;
    if r==0 || r==(nRows-1) || r==nRows, lw = 1.4; end
    line(axVote, [0.5, nTrials+0.5], [r+0.5, r+0.5], 'Color', [0.35 0.35 0.35], 'LineWidth', lw);
end

cellFontSz = max(6.5, min(10.5, floor(480/max(nTrials,1))));
for r = 1:nRows
    fw = 'normal';
    if r == nRows, fw = 'bold'; end
    for c = 1:nTrials
        text(axVote, c, r, sprintf('%d',voteMatrix(r,c)), ...
            'HorizontalAlignment','center','VerticalAlignment','middle', ...
            'FontSize',cellFontSz,'FontWeight',fw,'Color',[0.1 0.1 0.1]);
    end
end

xlim(axVote,[0.5, nTrials+0.5]);
ylim(axVote,[0.5, nRows+0.5]);
xticks(axVote,1:nTrials);
xticklabels(axVote,colLabels);
yticks(axVote,1:nRows);
yticklabels(axVote,rowLabels);
axVote.XAxisLocation = 'top';
axVote.TickLength = [0 0];
axVote.TickLabelInterpreter = 'none';
xlabel(axVote,'Trial Index');
title(axVote,sprintf('%s 5-Condition Majority Voting Table | Accuracy: %.2f%% (%d/%d)', ...
    methodName,accPct,nCorrect,nTrials),'Interpreter','none');
end

function localSafeExport(figHandle,filePath,dpi,closeAfter)
if ~isempty(figHandle) && all(isgraphics(figHandle))
    drawnow;
    if all(isgraphics(figHandle))
        exportgraphics(figHandle,filePath,'Resolution',dpi);
        if nargin>=4 && closeAfter && all(isgraphics(figHandle))
            close(figHandle);
        end
    else
        warning('Figure was closed before export completed; skipped saving %s',filePath);
    end
else
    warning('Figure handle is no longer valid (closed early); skipped saving %s',filePath);
end
end
