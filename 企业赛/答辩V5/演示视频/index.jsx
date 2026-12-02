import React from 'react';
import {AbsoluteFill, Audio, Composition, registerRoot, staticFile, useCurrentFrame} from 'remotion';
import {DURATION, FPS, renderFrame} from './artwork.mjs';

function Film({cues, soundtrack}) {
  const frame = useCurrentFrame();
  return <AbsoluteFill style={{backgroundColor: '#0B242C'}}>
    <div dangerouslySetInnerHTML={{__html: renderFrame(frame, cues)}} />
    <Audio src={staticFile(soundtrack)} />
  </AbsoluteFill>;
}

function toMilliseconds(time) {
  const [hours, minutes, seconds, millis] = time.split(/[:,]/).map(Number);
  return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis;
}

async function loadCaptions({props}) {
  if (props.cues.length) return {props};
  const response = await fetch(staticFile('captions.srt'));
  if (!response.ok) throw new Error('Place captions.srt in the public directory');
  const raw = (await response.text()).trim().replaceAll('\r', '');
  const cues = raw.split(/\n\s*\n/).map(block => {
    const [, timing, ...lines] = block.split('\n');
    const [start, end] = timing.split(' --> ');
    return {startMs: toMilliseconds(start), endMs: toMilliseconds(end), text: lines.join(' ')};
  });
  return {props: {...props, cues}};
}

function Root() {
  return <Composition id="IndustrialModel" component={Film} width={1920} height={1080}
    fps={FPS} durationInFrames={DURATION} calculateMetadata={loadCaptions} defaultProps={{cues: [], soundtrack: 'narration.wav'}} />;
}
registerRoot(Root);
