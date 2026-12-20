// Runs before the Lichtblick app (docker-compose.fm.yml adds it to index.html):
// 1. dark mode as the default (a scheme chosen in Lichtblick's settings is kept),
// 2. the stored layout is dropped when docker/lichtblick-layout.json changed, so every browser
//    shows the repository's layout without deleting it by hand,
// 3. the model trace panel (docker/lichtblick-model-trace) is installed once per browser.
try {
  const key = 'studio.app-configuration.colorScheme';
  if (!localStorage.getItem(key)) localStorage.setItem(key, JSON.stringify('dark'));
} catch (e) {}

try {
  // Synchronous on purpose: the delete must be queued before the app opens the database
  const xhr = new XMLHttpRequest();
  xhr.open('GET', 'vs-layout.json', false);
  xhr.send();
  if (xhr.status === 200) {
    let h = 0;
    for (let i = 0; i < xhr.responseText.length; i++) h = (h * 31 + xhr.responseText.charCodeAt(i)) | 0;
    const stamp = String(h);
    if (localStorage.getItem('vs-layout-hash') !== stamp) {
      indexedDB.deleteDatabase('lichtblick-layouts');
      localStorage.removeItem('studio.layout');  // the open layout is kept here as well
      localStorage.setItem('vs-layout-hash', stamp);
    }
  }
} catch (e) {}

(async () => {
  try {
    const meta = await (await fetch('vs-model-trace.meta.json', { cache: 'no-cache' })).json();
    const req = indexedDB.open('lichtblick-extensions-local', 1);
    req.onupgradeneeded = () => {  // same stores as Lichtblick creates
      const db = req.result;
      if (!db.objectStoreNames.contains('extensions')) db.createObjectStore('extensions', { keyPath: 'info.id' });
      if (!db.objectStoreNames.contains('metadata')) db.createObjectStore('metadata', { keyPath: 'id' });
    };
    const db = await new Promise((ok, err) => { req.onsuccess = () => ok(req.result); req.onerror = err; });
    const have = await new Promise((ok) => {
      const q = db.transaction('metadata').objectStore('metadata').get(meta.id);
      q.onsuccess = () => ok(q.result);
      q.onerror = () => ok(undefined);
    });
    if (have && have.version === meta.version && have.size === meta.size) { db.close(); return; }
    const content = new Uint8Array(await (await fetch('vs-model-trace.foxe', { cache: 'no-cache' })).arrayBuffer());
    const tx = db.transaction(['extensions', 'metadata'], 'readwrite');
    tx.objectStore('metadata').put(meta);
    tx.objectStore('extensions').put({ info: meta, content });
    await new Promise((ok, err) => { tx.oncomplete = ok; tx.onerror = err; });
    db.close();
    // The app may have read the extension list already: load once more to pick the panel up
    if (!sessionStorage.getItem('vs-ext-reloaded')) {
      sessionStorage.setItem('vs-ext-reloaded', '1');
      location.reload();
    }
  } catch (e) {
    console.warn('model trace panel not installed:', e);
  }
})();
