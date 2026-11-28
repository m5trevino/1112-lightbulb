import WaveSurfer from 'wavesurfer.js';

const LABEL_PLAY = 'PLAY EVIDENCE';
const instances = new Map();

function make(btn) {
  const id = btn.getAttribute('data-id');
  const url = btn.getAttribute('data-url');
  if (!id || !url) return null;
  if (instances.has(id)) return instances.get(id);
  const progress = btn.getAttribute('data-progress') || '#ffa02a';
  try {
    const ws = WaveSurfer.create({
      container: `#waveform-${id}`,
      waveColor: '#4a453d',
      progressColor: progress,
      cursorColor: '#f1d58c',
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
      height: 64,
      normalize: true,
      url,
    });
    ws.on('play', () => { btn.querySelector('.lbl').textContent = 'PAUSE'; btn.querySelector('.tri').textContent = '❚❚'; btn.classList.add('is-pressed'); });
    ws.on('pause', () => { btn.querySelector('.lbl').textContent = LABEL_PLAY; btn.querySelector('.tri').textContent = '▶'; btn.classList.remove('is-pressed'); });
    ws.on('finish', () => { btn.querySelector('.lbl').textContent = LABEL_PLAY; btn.querySelector('.tri').textContent = '▶'; btn.classList.remove('is-pressed'); });
    ws.on('error', (e) => {
      console.error('WaveSurfer Error:', e, url);
      btn.querySelector('.lbl').textContent = 'ERROR LOADING';
    });
    instances.set(id, ws);
    return ws;
  } catch (err) {
    console.error('Init Error:', err);
    return null;
  }
}

// Eager players (key evidence) render their waveform on load.
document.querySelectorAll('.play-btn[data-eager]').forEach(make);

// All players: click to play/pause (lazy ones are created on first click).
document.querySelectorAll('.play-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const fresh = !instances.has(btn.getAttribute('data-id'));
    const ws = make(btn);
    if (!ws) return;
    // pause any other playing clip so two never overlap
    instances.forEach((other) => { if (other !== ws && other.isPlaying()) other.pause(); });
    if (fresh) ws.once('ready', () => ws.play());
    else ws.playPause();
  });
});

// Lazy images inside closed drawers: load when opened.
document.querySelectorAll('details').forEach((d) => {
  d.addEventListener('toggle', () => {
    if (!d.open) return;
    d.querySelectorAll('img[data-src]').forEach((img) => { img.src = img.dataset.src; img.removeAttribute('data-src'); });
  });
});
