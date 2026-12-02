import React, {useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Player} from '@remotion/player';
import {GeneratedVideo} from './remotion_entry.jsx';

function timeLabel(frame, fps) {
  const seconds = Math.floor(frame / fps);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}.${String(frame % fps).padStart(2, '0')}`;
}

function MediaPlacement({assets, assetBase, playhead, fps, busy, add, pause}) {
  const [selected, setSelected] = useState('');
  const [mode, setMode] = useState('insert');
  const asset = assets.find(row => row.id === selected) || assets[0];
  if (!asset) return null;
  const placement = asset.kind === 'audio' ? 'audio' : mode === 'audio' && !asset.audio_duration ? 'insert' : mode;
  const src = assetBase.replace(/production-asset\/$/, 'media-bin/') + encodeURIComponent(asset.id);
  const submit = event => {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    add({
      op: 'place_media', asset: asset.id, mode: placement, at: values.get('at') || `${playhead}/${fps}`,
      source_start: values.get('source_start') || '0', duration: values.get('duration') || null,
      fit: values.get('fit') || 'contain', overlay_style: values.get('overlay_style'),
      include_audio: values.has('include_audio'), gain: Number(values.get('gain') ?? 1),
    });
  };
  return <details className="shot-replacement live-media-placement">
    <summary>Place media from the bin</summary>
    <form className="shot-form" onSubmit={submit}>
      <label className="field">Media asset<select aria-label="Media asset" value={asset.id} disabled={busy}
        onChange={event => setSelected(event.target.value)}>
        {assets.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
      </select></label>
      <details className="shot-replacement">
        <summary>Preview selected asset</summary>
        {asset.kind === 'image' ? <img src={src} alt={asset.label} loading="lazy" />
          : asset.kind === 'video' ? <video src={src} controls playsInline preload="none" onPlay={pause} />
          : <audio src={src} controls preload="none" onPlay={pause} />}
      </details>
      <label className="field">Place as<select aria-label="Place as" value={placement} disabled={busy}
        onChange={event => setMode(event.target.value)}>
        {asset.kind !== 'audio' && <><option value="insert">Insert a shot</option><option value="overlay">Visual overlay</option></>}
        {asset.audio_duration && <option value="audio">Independent audio track</option>}
      </select></label>
      <div className="delivery-range">
        <label className="field">Timeline start (seconds)<input name="at" type="number" min="0" step="any"
          placeholder={`Playhead · ${(playhead / fps).toFixed(2)}s`} disabled={busy} /></label>
        {asset.kind !== 'image' && <label className="field">Source start (seconds)<input name="source_start" type="number"
          min="0" step="any" placeholder="0" disabled={busy} /></label>}
        <label className="field">Length (seconds)<input name="duration" type="number" min="0" step="any"
          placeholder={asset.kind === 'image' ? '3' : 'Fit available media'} disabled={busy} /></label>
        {placement !== 'audio' && <label className="field">Picture fit<select name="fit" disabled={busy}>
          <option value="contain">Keep the whole image</option><option value="cover">Fill the frame</option>
        </select></label>}
        {placement === 'overlay' && <label className="field">Overlay style<select name="overlay_style" disabled={busy}>
          <option value="picture_in_picture">Corner inset</option><option value="overlay">Full-frame overlay</option>
          <option value="replace">Full-frame cutaway</option>
        </select></label>}
        {placement === 'audio' && <label className="field">Volume (0–1)<input name="gain" type="number"
          min="0" max="1" step="any" defaultValue="1" disabled={busy} /></label>}
      </div>
      {placement === 'insert' && !!asset.audio_duration && <label>
        <input name="include_audio" type="checkbox" defaultChecked disabled={busy} /> Include clip audio
      </label>}
      <button className="secondary-btn" type="submit" disabled={busy}>Add to draft</button>
    </form>
  </details>;
}

function ClipMix({clip, track, voiceGain, fps, busy, apply}) {
  const at = `${clip.start_frame}/${fps}`;
  const seconds = clip.duration_frames / fps;
  const gain = track?.gain ?? voiceGain ?? 1;
  const submit = event => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const fadeIn = data.get('fade_in');
    const fadeOut = data.get('fade_out');
    const next = {op: 'audio_clip_mix', track: track?.id ?? null, at, gain: Number(data.get('gain')) / 100};
    if (fadeIn) next.fade_in = fadeIn;
    if (fadeOut) next.fade_out = fadeOut;
    apply(next);
  };
  return <div className="live-clip-mix">
    <h4>{track?.name || 'Voice'} · {timeLabel(clip.start_frame, fps)}</h4>
    <form className="shot-form" onSubmit={submit}>
      <div className="delivery-range">
        <label className="field">Clip volume (%)<input name="gain" type="number" min="0" max="100" step="any"
          defaultValue={(clip.gain ?? 1) * 100} required disabled={busy} /></label>
        <label className="field">Fade in (seconds)<input name="fade_in" type="number" min="0" max={seconds} step="any"
          placeholder={String((clip.fade_in_frames ?? 0) / fps)} disabled={busy} /></label>
        <label className="field">Fade out (seconds)<input name="fade_out" type="number" min="0" max={seconds} step="any"
          placeholder={String((clip.fade_out_frames ?? 0) / fps)} disabled={busy} /></label>
      </div>
      <button className="secondary-btn" type="submit" disabled={busy}>Apply clip mix</button>
    </form>
    <form className="shot-form" onSubmit={event => {
      event.preventDefault();
      const value = Number(new FormData(event.currentTarget).get('level')) / 100;
      apply(track ? {op: 'audio_track_gain', id: track.id, gain: value} : {op: 'voice_gain', gain: value});
    }}>
      <label className="field">Track volume (%)<input name="level" type="number" min="0" max="100" step="any"
        defaultValue={gain * 100} required disabled={busy} /></label>
      <button className="secondary-btn" type="submit" disabled={busy}>Apply track volume</button>
    </form>
  </div>;
}

function Timeline({initial, assetBase, plan, reload, preview, mediaBin}) {
  const player = useRef(null);
  const active = useRef(true);
  const dragged = useRef(null);
  const [draft, setDraft] = useState(initial);
  const {timeline, operations} = draft;
  const [playhead, setPlayhead] = useState(0);
  const [selection, setSelection] = useState(null);
  const [mixSelection, setMixSelection] = useState(null);
  const [chapter, setChapter] = useState('');
  const [error, setError] = useState(initial.error);
  const [busy, setBusy] = useState(false);
  const [conflict, setConflict] = useState(false);

  useEffect(() => {
    const current = player.current;
    const onFrame = ({detail}) => setPlayhead(detail.frame);
    current.addEventListener('frameupdate', onFrame);
    active.current = true;
    return () => {
      active.current = false;
      current.removeEventListener('frameupdate', onFrame);
    };
  }, []);

  const seek = (frame) => player.current?.seekTo(Math.max(0, Math.min(timeline.duration_frames - 1, frame)));
  const updateDraft = async (next) => {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const updated = await (next === null ? reload() : plan(draft, next));
      if (!active.current) return;
      player.current.pause();
      setDraft(updated);
      setConflict(false);
      setError(updated.error);
      const planned = updated.timeline;
      if (![...planned.scenes, ...(planned.overlays || [])].some(clip => clip.id === selection)) setSelection(null);
    } catch (failure) {
      if (active.current) {
        setError(failure.message);
        setConflict(failure.status === 409);
      }
    } finally {
      if (active.current) setBusy(false);
    }
  };
  const add = operation => updateDraft([...operations, operation]);
  const move = (shot, target) => {
    if (!shot || shot === target) return;
    const ids = timeline.scenes.map(item => item.id);
    const destination = ids.indexOf(target);
    if (destination < 0 || !ids.includes(shot)) return;
    ids.splice(ids.indexOf(shot), 1);
    ids.splice(destination, 0, shot);
    add({op: 'reorder', shots: ids});
  };
  const selected = timeline.scenes.find(item => item.id === selection);
  const index = timeline.scenes.indexOf(selected);
  const full = [{start_frame: 0, duration_frames: timeline.duration_frames}];
  const voice = timeline.audio.voice_clips || (timeline.audio.narration ? full : []);
  const mixTrack = timeline.audio.tracks?.find(track => track.id === mixSelection?.track);
  const mixClip = mixSelection && (mixSelection.track === null ? voice : mixTrack?.clips)
    ?.find(clip => clip.start_frame === mixSelection.start);
  const frame = Math.min(playhead, timeline.duration_frames - 1);
  const marker = timeline.markers?.find(row => row.start_frame === frame);
  const waveUrl = (src) => assetBase.replace(/production-asset\/$/, 'production-waveform/') + encodeURIComponent(src);
  const block = (clip) => ({
    left: `${100 * clip.start_frame / timeline.duration_frames}%`,
    width: `${100 * clip.duration_frames / timeline.duration_frames}%`,
  });
  const lane = (label, elements) => <div className="live-lane"><span>{label}</span><div className="live-track">
    {elements}
  </div></div>;
  const audioLane = (name, clips, source, track) => lane(name, clips.map((clip) => {
    const path = clip.src || source;
    return <button type="button" key={clip.start_frame} className="live-segment sound" style={block(clip)}
      aria-pressed={track === undefined ? undefined : mixSelection?.track === track && mixSelection?.start === clip.start_frame}
      onClick={() => {
        seek(clip.start_frame);
        if (track !== undefined) setMixSelection({track, start: clip.start_frame});
      }} title={name} aria-label={`${name} at ${timeLabel(clip.start_frame, timeline.fps)}`}>
      {path && <img alt="" loading="lazy" src={waveUrl(path)} />}
    </button>;
  }));

  return <>
    <div className="live-picture">
      <Player ref={player} component={GeneratedVideo} inputProps={{timeline, assetBase}}
        durationInFrames={timeline.duration_frames} fps={timeline.fps}
        compositionWidth={timeline.width} compositionHeight={timeline.height}
        controls playsInline acknowledgeRemotionLicense
        style={{width: '100%', maxHeight: 460}}
        errorFallback={({error: failure}) => <p role="alert">Live playback failed. {failure.message}</p>} />
    </div>
    <div className="live-clock">
      <output aria-label="Playhead" data-saved-playhead={operations.length ? undefined : playhead}>{timeLabel(playhead, timeline.fps)}</output>
      <input type="range" min="0" max={timeline.duration_frames - 1}
        value={Math.min(playhead, timeline.duration_frames - 1)}
        onChange={event => seek(Number(event.target.value))} aria-label="Scrub timeline" />
      <span>{timeLabel(timeline.duration_frames, timeline.fps)}</span>
    </div>
    {lane('Picture', timeline.scenes.map((shot, number) => <button type="button" key={shot.id}
      className="live-segment picture" aria-pressed={shot.id === selection} style={block(shot)} draggable={!busy}
      onDragStart={() => { dragged.current = shot.id; }}
      onDragOver={event => event.preventDefault()}
      onDrop={event => { event.preventDefault(); move(dragged.current, shot.id); dragged.current = null; }}
      onClick={() => { setSelection(shot.id); seek(shot.start_frame); }} title={shot.label || shot.producer || 'Shot'}>
      <span>{number + 1}</span>
    </button>))}
    {audioLane('Voice', voice, timeline.audio.narration, null)}
    {audioLane('Music', timeline.audio.music ? full : [], timeline.audio.music)}
    {(timeline.audio.tracks || []).map(track => <div key={track.id}>
      {audioLane(track.name, track.clips, undefined, track.id)}
      <button type="button" className="secondary-btn" disabled={busy || !track.clips.length}
        onClick={() => add({op: 'audio_track_gain', id: track.id, gain: track.gain === 0 ? 1 : 0})}>
        {track.gain === 0 ? `Restore ${track.name}` : `Mute ${track.name}`}
      </button>
      <button type="button" className="secondary-btn" disabled={busy}
        onClick={() => add({op: 'audio_track_remove', id: track.id})}>Remove {track.name}</button>
    </div>)}
    {mixClip && <ClipMix key={`${mixSelection.track}:${mixClip.start_frame}:${draft.token}`} clip={mixClip} track={mixTrack}
      voiceGain={timeline.audio.voice_gain} fps={timeline.fps} busy={busy} apply={add} />}
    {[...new Set((timeline.overlays || []).map(clip => clip.track))].map(track => <React.Fragment key={track}>
      {lane(`Overlay ${track}`, timeline.overlays.filter(clip => clip.track === track).map(clip => <button key={clip.id}
        type="button" className="live-segment picture" aria-pressed={selection === clip.id} style={block(clip)}
        onClick={() => { setSelection(clip.id); seek(clip.start_frame); }} title={clip.label || clip.mode || 'Overlay'}>Overlay</button>))}
    </React.Fragment>)}
    {lane('Captions', timeline.captions.map(cue => <button type="button" key={cue.id}
      className="live-segment caption" style={block(cue)} title={cue.text} onClick={() => seek(cue.start_frame)}>{cue.text}</button>))}
    <details className="shot-replacement">
      <summary>Chapters</summary>
      {timeline.markers?.length > 0 && <div className="live-edit-controls">{timeline.markers.map((row, index) =>
        <button key={index} type="button" className="secondary-btn"
          onClick={() => { seek(row.start_frame); setChapter(row.text); }}>
          {timeLabel(row.start_frame, timeline.fps)} · {row.text}
        </button>)}</div>}
      <form className="shot-form" onSubmit={event => {
        event.preventDefault();
        add({op: "marker_set", at: `${frame}/${timeline.fps}`, text: chapter});
      }}>
        <label className="field">Chapter title<input value={chapter} onChange={event => setChapter(event.target.value)}
          maxLength={120} required disabled={busy} /></label>
        <button className="secondary-btn" type="submit" disabled={busy}>Set chapter at playhead</button>
        {marker && <button className="secondary-btn" type="button" disabled={busy}
          onClick={() => add({op: "marker_remove", at: `${frame}/${timeline.fps}`})}>Remove chapter at playhead</button>}
      </form>
    </details>
    <MediaPlacement assets={mediaBin} assetBase={assetBase} playhead={playhead} fps={timeline.fps} busy={busy} add={add}
      pause={() => player.current.pause()} />
    <div className="live-edit-controls">
      {selected && <>
        <button type="button" className="secondary-btn" disabled={busy || index < 1}
          onClick={() => move(selected.id, timeline.scenes[index - 1].id)}>Move earlier</button>
        <button type="button" className="secondary-btn" disabled={busy || index + 1 >= timeline.scenes.length}
          onClick={() => move(selected.id, timeline.scenes[index + 1].id)}>Move later</button>
        <button type="button" className="secondary-btn"
          disabled={busy || playhead <= selected.start_frame || playhead >= selected.start_frame + selected.duration_frames}
          onClick={() => add({op: 'split', id: selected.id, at: `${playhead}/${timeline.fps}`})}>Split at playhead</button>
      </>}
      {timeline.overlays?.some(clip => clip.id === selection) && <button type="button" className="secondary-btn" disabled={busy}
        onClick={() => add({op: 'overlay_remove', id: selection})}>Remove overlay</button>}
      <button type="button" className="secondary-btn" disabled={busy || !voice.length}
        onClick={() => add({op: 'voice_gain', gain: timeline.audio.voice_gain === 0 ? 1 : 0})}>
        {timeline.audio.voice_gain === 0 ? 'Restore voice' : 'Mute voice'}</button>
      <button type="button" className="primary-btn" disabled={busy || conflict || draft.error || !operations.length}
        onClick={() => preview(draft)}>
        Review and save
      </button>
      {operations.length > 0 && <button type="button" className="secondary-btn" disabled={busy}
        onClick={() => updateDraft(operations.slice(0, -1))}>Undo draft edit</button>}
    </div>
    {busy ? <p role="status">Saving draft…</p> : operations.length > 0 && <p role="status">Draft saved</p>}
    {error && <p role="alert">{error}</p>}
    {conflict && <button type="button" className="secondary-btn" disabled={busy} onClick={() => updateDraft(null)}>Reload saved draft</button>}
  </>;
}

export function mount(element, options) {
  const root = createRoot(element);
  const updateMedia = mediaBin => root.render(<Timeline {...options} mediaBin={mediaBin} />);
  updateMedia(options.mediaBin);
  return {unmount: () => root.unmount(), updateMedia};
}
