function [events, frameLog, trialInfo] = Sudoku_SSVEP_Offline()
% Offline EEG acquisition / training stimulus (MATLAB R2019a + Psychtoolbox).
% No MQTT, no classifier, no prediction wait. Each completed trial advances.
% NeuroScan hardware codes: 1=start, 10=cue, 11=flicker onset,
% 20=flicker offset, 201..209=ground-truth digit, 4=complete, 9=abort.
% Fixation (2) and gaze preparation are local logs only, as in the original.
% Save EEG in CURRY/NeuroScan separately. No CSV/MAT is written here.

assert(exist('Screen','file')~=0,'Psychtoolbox is required.');
sca;
useHardwareTrigger = false;        % false=筆電純畫面測試, true=實驗室腦波儀收案
if useHardwareTrigger
    config_io;                     % Original hardware initialization script
end
address = hex2dec('4FD8');         % Original trigger port address
KbName('UnifyKeyNames');
spaceKey = KbName('space');
escKey = KbName('ESCAPE');

% ==================== STIMULUS CONFIGURATION ====================
freq = [9 10 11 12 13 14 15 16 17]; % digit 1..9 -> Hz
stimShape = 1;                     % 0=circle, 1=square
stimWave = 0;                      % 0=sine, 1=square
stimScale = 1.25;
boardScale = 0.82;
prepareSec = 1.0;
stimDuration = 4.6;                % 4.5 s EEG window + 0.1 s guard
stimBackground = 24;
stimLow = 50;
stimHigh = 255;
hideBoardDuringFlicker = false;
positionOrder = 1:9;
labelDelay = 0.10;                 % separate STIM_OFF and TARGET_LABEL
feedbackSec = 1.0;
% ================================================================

board = [5 3 4 0 7 8 0 1 2;
         6 0 2 1 9 5 3 4 0;
         0 9 8 0 4 2 5 6 7;
         8 0 9 7 6 1 4 0 3;
         4 2 0 8 5 3 0 9 1;
         7 1 3 9 0 0 8 5 6;
         9 6 1 5 3 7 2 0 0;
         2 8 7 4 0 0 6 3 5;
         0 4 0 2 8 6 1 7 9];
answer = [5 3 4 6 7 8 9 1 2;
          6 7 2 1 9 5 3 4 8;
          1 9 8 3 4 2 5 6 7;
          8 5 9 7 6 1 4 2 3;
          4 2 6 8 5 3 7 9 1;
          7 1 3 9 2 4 8 5 6;
          9 6 1 5 3 7 2 8 4;
          2 8 7 4 1 9 6 3 5;
          3 4 5 2 8 6 1 7 9];
[rr,cc] = find(board==0);          % same column-major order as original
emptyPos = [rr cc];
assert(size(emptyPos,1)==18,'Expected 18 blank cells.');
assert(all(board(board~=0)==answer(board~=0)),'Board and solution mismatch.');
assert(isequal(sort(positionOrder),1:9),'Invalid position order.');
assert(numel(freq)==9 && numel(unique(freq))==9 && all(freq>0));
assert(stimDuration>=4.5 && prepareSec>=0);

% Output logs are kept in memory.
logRows = cell(0,10);
trialRows = cell(0,11);
frameLog = zeros(0,4);             % trial, requested VBL, actual VBL, skipped
sessionT0 = NaN;
started = false;
finished = false;
stimActive = false;
trialNo = 0; targetRow = NaN; targetCol = NaN; targetNum = NaN;
abortRun = false;

screenCleanup = onCleanup(@() sca); %#ok<NASGU>
Screen('Preference','SkipSyncTests',0);
[window,rect] = Screen('OpenWindow',max(Screen('Screens')),[0 0 0]);
Screen('ColorRange',window,255,1);
white=255; black=0;
[xCenter,yCenter] = RectCenter(rect);
ifi = Screen('GetFlipInterval',window);
assert(isfinite(ifi) && ifi>0 && max(freq)<0.5/ifi, ...
    'Refresh rate too low for the selected frequencies.');
W=RectWidth(rect); H=RectHeight(rect); shortSide=min(W,H);
cellSize=max(18,round(max(28,round(H*0.038))*boardScale));
boardWidth=9*cellSize; boardHeight=boardWidth;
startX=xCenter-boardWidth/2; startY=yCenter-boardHeight/2;
boxW=round(max(60,round(H*0.11))*stimScale); boxH=boxW;
edgePadding=max(12,round(shortSide*0.03));
boardGap=max(14,round(shortSide*0.022));
targetGap=max(18,round(shortSide*0.028));
xLeft=rect(1)+edgePadding+boxW/2;
xRight=rect(3)-edgePadding-boxW/2;
yTop=rect(2)+edgePadding+boxH/2;
yBottom=rect(4)-edgePadding-boxH/2;
assert(xRight>xLeft && yBottom>yTop,'Screen too small.');
xBottom=linspace(xLeft,xRight,4);
slotXY=[xLeft yTop; xCenter yTop; xRight yTop; xLeft yCenter; ...
        xRight yCenter; xBottom(1) yBottom; xBottom(2) yBottom; ...
        xBottom(3) yBottom; xBottom(4) yBottom];
stimRects=zeros(4,9); minTargetGap=Inf; minBoardGap=Inf;
for k=1:9
    p=slotXY(positionOrder(k),:);
    stimRects(:,k)=CenterRectOnPoint([0 0 boxW boxH],p(1),p(2)).';
    gx=max(0,abs(p(1)-xCenter)-(boxW+boardWidth)/2);
    gy=max(0,abs(p(2)-yCenter)-(boxH+boardHeight)/2);
    minBoardGap=min(minBoardGap,hypot(gx,gy));
    for j=1:k-1
        q=slotXY(positionOrder(j),:);
        gx=max(0,abs(p(1)-q(1))-boxW);
        gy=max(0,abs(p(2)-q(2))-boxH);
        minTargetGap=min(minTargetGap,hypot(gx,gy));
    end
end
assert(minBoardGap>=boardGap && minTargetGap>=targetGap, ...
    'Layout does not fit. Reduce stimScale or boardScale.');
Screen('TextSize',window,round(boxH*0.45));
digitText=cell(1,9); digitXY=zeros(9,2);
for k=1:9
    digitText{k}=num2str(k);
    b=Screen('TextBounds',window,digitText{k});
    [cx,cy]=RectCenter(stimRects(:,k).');
    digitXY(k,:)=[cx-(b(3)-b(1))/2,cy+(b(4)-b(2))/2];
end
nStimFrames=ceil(stimDuration/ifi);
phaseCycles=((0:nStimFrames-1)'*ifi)*freq;
if stimWave==0
    luminance=round(stimLow+(stimHigh-stimLow)*(1+sin(2*pi*phaseCycles))/2);
else
    luminance=stimLow+(stimHigh-stimLow)*(mod(phaseCycles+1e-9,1)<0.5);
end
fprintf('OFFLINE | %.2f Hz display | %.2f s flicker | %d trials\n',1/ifi,stimDuration,size(emptyPos,1));
fprintf('Digit frequencies: %s Hz\n',mat2str(freq));

try
    Screen('FillRect',window,black);
    Screen('TextSize',window,max(24,min(64,round(W*0.035))));
    DrawFormattedText(window,'OFFLINE - Press SPACE to start (ESC to exit)', ...
        'center','center',white);
    Screen('Flip',window);
    [abortRun,~]=waitSpace(spaceKey,escKey);
    if ~abortRun
        sessionT0=GetSecs;
        sendTrigger(useHardwareTrigger,address,1); started=true;
        logRows(end+1,:)={0,1,'EXPERIMENT_START',0,NaN,NaN,NaN,NaN,NaN,NaN};
        Screen('TextSize',window,150);
        for count=3:-1:1
            Screen('FillRect',window,black);
            DrawFormattedText(window,num2str(count),'center','center',white);
            t=Screen('Flip',window);
            abortRun=waitUntil(t+1,escKey);
            if abortRun, break; end
        end
        if ~abortRun
            Screen('FillRect',window,black);
            Screen('TextSize',window,500);
            DrawFormattedText(window,'+','center','center',white);
            t=Screen('Flip',window);
            logRows(end+1,:)={t-sessionT0,2,'FIXATION_ON',0,NaN,NaN,NaN,NaN,NaN,NaN};
            abortRun=waitUntil(t+0.5,escKey);
        end
    end
    if ~abortRun
        % Allocate once and reuse: no texture allocation inside flicker loop.
        boardBuffer=Screen('OpenOffscreenWindow',window,black,rect);
        for trialNo=1:size(emptyPos,1)
            targetRow=emptyPos(trialNo,1); targetCol=emptyPos(trialNo,2);
            targetNum=answer(targetRow,targetCol);
            fprintf('\nTrial %02d/18 | target %d | %.1f Hz\n',trialNo,targetNum,freq(targetNum));
            drawBoard(boardBuffer,board,targetRow,targetCol,startX,startY,cellSize);
            Screen('DrawTexture',window,boardBuffer);
            drawTargets(window,stimRects,digitText,digitXY,stimShape,40*ones(1,9),boxH);
            cueOn=Screen('Flip',window);
            sendTrigger(useHardwareTrigger,address,10);
            logRows(end+1,:)={cueOn-sessionT0,10,'CUE_ON',trialNo,targetRow,targetCol,targetNum,NaN,NaN,NaN};
            [abortRun,pressTime]=waitSpace(spaceKey,escKey);
            if abortRun, break; end
            thinkingSec=pressTime-cueOn;
            fprintf('Thinking time: %.3f s\n',thinkingSec);

            if prepareSec>0
                drawBackground(window,boardBuffer,hideBoardDuringFlicker,stimBackground);
                drawTargets(window,stimRects,digitText,digitXY,stimShape,100*ones(1,9),boxH);
                t=Screen('Flip',window);
                logRows(end+1,:)={t-sessionT0,NaN,'GAZE_PREP_ON',trialNo,targetRow,targetCol,targetNum,NaN,NaN,NaN};
                abortRun=waitUntil(t+prepareSec,escKey);
                if abortRun, break; end
            end

            % First actual flicker frame defines the phase/time origin.
            drawBackground(window,boardBuffer,hideBoardDuringFlicker,stimBackground);
            drawTargets(window,stimRects,digitText,digitXY,stimShape,luminance(1,:),boxH);
            stimOn=Screen('Flip',window);
            sendTrigger(useHardwareTrigger,address,11); stimActive=true;
            logRows(end+1,:)={stimOn-sessionT0,11,'STIM_ON',trialNo,targetRow,targetCol,targetNum,NaN,NaN,NaN};
            tf=zeros(nStimFrames,4); n=1;
            tf(n,:)=[trialNo,stimOn,stimOn,0];
            vbl=stimOn;
            while true
                [~,~,keys]=KbCheck;
                if keys(escKey), abortRun=true; break; end
                lastIdx=round((vbl-stimOn)/ifi);
                % Next display slot; skip already missed slots, not phase time.
                idx=max(lastIdx+1,ceil((GetSecs-stimOn)/ifi+0.5));
                if idx>=nStimFrames, break; end
                requested=stimOn+idx*ifi;
                drawBackground(window,boardBuffer,hideBoardDuringFlicker,stimBackground);
                drawTargets(window,stimRects,digitText,digitXY,stimShape,luminance(idx+1,:),boxH);
                newVbl=Screen('Flip',window,requested-0.5*ifi);
                n=n+1;
                tf(n,:)=[trialNo,requested,newVbl,max(0,round((newVbl-vbl)/ifi)-1)];
                vbl=newVbl;
            end
            Screen('DrawTexture',window,boardBuffer);
            if abortRun
                stimOff=Screen('Flip',window);
            else
                stimOff=Screen('Flip',window,stimOn+(nStimFrames-0.5)*ifi);
            end
            sendTrigger(useHardwareTrigger,address,20); stimActive=false;
            logRows(end+1,:)={stimOff-sessionT0,20,'STIM_OFF',trialNo,targetRow,targetCol,targetNum,NaN,NaN,NaN};
            actualSec=stimOff-stimOn;
            skipped=sum(tf(1:n,4))+max(0,round((stimOff-vbl)/ifi)-1);
            frameLog=[frameLog;tf(1:n,:)]; %#ok<AGROW>
            if abortRun
                trialRows(end+1,:)={trialNo,targetRow,targetCol,targetNum,freq(targetNum),thinkingSec, ...
                    stimOn-sessionT0,stimOff-sessionT0,actualSec,skipped,'ABORTED'};
                break;
            end
            timingOK=actualSec>=4.5 && skipped==0;
            fprintf('Actual flicker %.4f s | skipped %d frames\n',actualSec,skipped);
            if ~timingOK
                fprintf(2,'Timing warning: check frameLog and EEG markers.\n');
            end
            % Offline ground truth label. No model or MQTT result is needed.
            abortRun=waitUntil(stimOff+labelDelay,escKey);
            if abortRun
                trialRows(end+1,:)={trialNo,targetRow,targetCol,targetNum,freq(targetNum),thinkingSec, ...
                    stimOn-sessionT0,stimOff-sessionT0,actualSec,skipped,'ABORTED'};
                break;
            end
            board(targetRow,targetCol)=targetNum;
            drawBoard(boardBuffer,board,targetRow,targetCol,startX,startY,cellSize);
            Screen('DrawTexture',window,boardBuffer);
            labelTime=Screen('Flip',window);
            answerCode=200+targetNum;
            sendTrigger(useHardwareTrigger,address,answerCode);
            logRows(end+1,:)={labelTime-sessionT0,answerCode,'TARGET_LABEL',trialNo,targetRow,targetCol,targetNum,NaN,NaN,NaN};
            if timingOK, status='RECORDED'; else, status='TIMING_WARNING'; end
            trialRows(end+1,:)={trialNo,targetRow,targetCol,targetNum,freq(targetNum),thinkingSec, ...
                stimOn-sessionT0,stimOff-sessionT0,actualSec,skipped,status};
            fprintf('Event %d | target %d | %s\n',answerCode,targetNum,status);
            abortRun=waitUntil(labelTime+feedbackSec,escKey);
            if abortRun, break; end
        end
        Screen('Close',boardBuffer);
    end
    if started && abortRun
        sendTrigger(useHardwareTrigger,address,9);
        logRows(end+1,:)={GetSecs-sessionT0,9,'ESCAPE',trialNo,targetRow,targetCol,targetNum,NaN,NaN,NaN};
        finished=true;
    elseif started
        Screen('FillRect',window,black);
        Screen('TextSize',window,100);
        DrawFormattedText(window,'Completed!','center','center',white);
        t=Screen('Flip',window);
        sendTrigger(useHardwareTrigger,address,4); finished=true;
        logRows(end+1,:)={t-sessionT0,4,'EXPERIMENT_COMPLETE',trialNo,NaN,NaN,NaN,NaN,NaN,NaN};
        WaitSecs(2);
    end
catch ME
    % Do not leave the hardware recording with a fictitious completed trial.
    if started && ~finished
        if stimActive
            try
                Screen('FillRect',window,black); Screen('Flip',window);
                sendTrigger(useHardwareTrigger,address,20);
            catch
            end
        end
        try
            sendTrigger(useHardwareTrigger,address,9);
        catch
        end
    end
    rethrow(ME);
end
sca;
events=cell2table(logRows,'VariableNames', ...
    {'TimeSec','Code','Event','Trial','Row','Col','TargetNum','ResponseNum','ReactionTimeSec','Correct'}, ...
    'DimensionNames',{'Entry','Variables'});
events.AnswerNum=nan(height(events),1);
labelRows=strcmp(events.Event,'TARGET_LABEL');
events.AnswerNum(labelRows)=events.TargetNum(labelRows);
trialInfo=cell2table(trialRows,'VariableNames', ...
    {'Trial','Row','Col','TargetDigit','FrequencyHz','ThinkingSec','StimOnSec', ...
     'StimOffSec','ActualFlickerSec','SkippedFrames','Statu s'}, ...
    'DimensionNames',{'Entry','Variables'});
if nargout==0
    assignin('base','events',events);
    assignin('base','eventLog',logRows);
    assignin('base','frameLog',frameLog);
    assignin('base','trialInfo',trialInfo);
end
fprintf('\nOffline run ended. EEG must be saved separately in CURRY.\n');
end

function sendTrigger(useHardwareTrigger,address,code)
if useHardwareTrigger
    event(address,code);
else
    fprintf('[SimTrigger] code = %d\n',code);
end
end

function drawBoard(win,board,tr,tc,sx,sy,cs)
Screen('FillRect',win,0);
Screen('TextSize',win,round(cs*0.55));
for r=1:9
    for c=1:9
        rect=[sx+(c-1)*cs,sy+(r-1)*cs,sx+c*cs,sy+r*cs];
        if r==tr && c==tc
            Screen('FillRect',win,[255 255 0],rect);
            Screen('FrameRect',win,255,rect,3); color=0;
        else
            Screen('FrameRect',win,255,rect,1); color=255;
        end
        if board(r,c)~=0
            txt=num2str(board(r,c)); b=Screen('TextBounds',win,txt);
            [cx,cy]=RectCenter(rect);
            DrawFormattedText(win,txt,cx-(b(3)-b(1))/2,cy+(b(4)-b(2))/2,color);
        end
    end
end
for k=0:3
    y=sy+3*k*cs; x=sx+3*k*cs;
    Screen('DrawLine',win,255,sx,y,sx+9*cs,y,3);
    Screen('DrawLine',win,255,x,sy,x,sy+9*cs,3);
end
end

function drawBackground(win,buf,hideBoard,bg)
if hideBoard
    Screen('FillRect',win,bg);
else
    Screen('DrawTexture',win,buf);
end
end

function drawTargets(win,rects,txt,xy,shape,intensity,boxH)
colors=repmat(double(intensity(:).'),3,1);
if shape==0
    Screen('FillOval',win,colors,rects);
    Screen('FrameOval',win,255,rects,3);
else
    Screen('FillRect',win,colors,rects);
    Screen('FrameRect',win,255,rects,3);
end
Screen('TextSize',win,round(boxH*0.45));
for k=1:numel(txt)
    if intensity(k)>152, color=0; else, color=255; end
    DrawFormattedText(win,txt{k},xy(k,1),xy(k,2),color);
end
end

function [abortRun,keyTime]=waitSpace(spaceKey,escKey)
abortRun=false; armed=false;
while true
    [~,keyTime,keys]=KbCheck;
    if keys(escKey), abortRun=true; return; end
    if ~keys(spaceKey)
        armed=true;
    elseif armed
        return;
    end 
    WaitSecs('YieldSecs',0.005);
end
end

function abortRun=waitUntil(deadline,escKey)
abortRun=false;
while GetSecs<deadline
    [~,~,keys]=KbCheck;    
    if keys(escKey), abortRun=true; return; end
    WaitSecs('YieldSecs',0.002);
end
end