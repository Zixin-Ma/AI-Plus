import React from 'react';
import {AbsoluteFill, Audio, Composition, registerRoot, staticFile, useCurrentFrame} from 'remotion';
import {DURATION, FPS, renderFrame} from './film.mjs';

function EvidenceFilm({hero}) {
  const frame = useCurrentFrame();
  return <AbsoluteFill style={{backgroundColor: '#081722'}}>
    <div dangerouslySetInnerHTML={{__html: renderFrame(frame, hero)}} />
    <Audio src={staticFile('narration.wav')} />
  </AbsoluteFill>;
}

async function loadIllustration() {
  const response = await fetch(staticFile('engine.jpg'));
  if (!response.ok) throw new Error('Engine illustration is missing from the public directory');
  const blob = await response.blob();
  const hero = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
  return {props: {hero}};
}

function Root() {
  return <Composition id="EvidenceFilm" component={EvidenceFilm}
    width={1920} height={1080} fps={FPS} durationInFrames={DURATION}
    defaultProps={{hero: ''}} calculateMetadata={loadIllustration} />;
}

registerRoot(Root);
