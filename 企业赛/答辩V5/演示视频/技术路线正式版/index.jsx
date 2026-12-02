import React from 'react';
import {AbsoluteFill, Audio, Composition, registerRoot, staticFile, useCurrentFrame} from 'remotion';
import {DURATION, FPS, renderFrame} from './film.mjs';

function MethodRoute() {
  const frame = useCurrentFrame();
  return (
    <AbsoluteFill style={{backgroundColor: '#091722'}}>
      <div dangerouslySetInnerHTML={{__html: renderFrame(frame)}} />
      <Audio src={staticFile('narration.wav')} />
    </AbsoluteFill>
  );
}

function Root() {
  return <Composition id="MethodRoute" component={MethodRoute} width={1920} height={1080} fps={FPS} durationInFrames={DURATION} />;
}

registerRoot(Root);
