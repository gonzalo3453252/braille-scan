function requireFile(url, signal) {
    return fetch(url, {signal}).then(response => {
        if (!response.ok) throw Error('Recurso local inaccesible');
        return response;
    });
}

const bridge = window.AndroidOffline;
let translation = null;

function stopTranslation(id) {
    const work = translation;
    if (!work || (id != null && work.id !== id)) return;
    translation = null;
    work.controller.abort();
    work.worker.terminate();
}

function translationCall(work, name, args, transfer = []) {
    const id = ++work.serial;
    return new Promise((resolve, reject) => {
        const signal = work.controller.signal;
        if (signal.aborted) {
            reject(signal.reason);
            return;
        }
        const aborted = () => reject(signal.reason);
        signal.addEventListener('abort', aborted, {once:true});
        work.worker.onmessage = ({data}) => {
            if (data.id !== id) return;
            signal.removeEventListener('abort', aborted);
            if (data.error) reject(Error(data.error.message)); else resolve(data.result);
        };
        work.worker.onerror = () => {
            signal.removeEventListener('abort', aborted);
            reject(Error('No se pudo iniciar la traducción local'));
        };
        work.worker.postMessage({id, name, args}, transfer);
    });
}

async function translate(id, from, to, text) {
    stopTranslation();
    let worker;
    try {
        worker = new Worker(new URL('./berg/worker/translator-worker.js', import.meta.url));
    } catch (error) {
        bridge.translated(id, false, String(error));
        return;
    }
    const work = {id, worker, serial: 0, controller: new AbortController()};
    translation = work;
    try {
        const signal = work.controller.signal;
        const registry = await (await requireFile('./models.json', signal)).json();
        const models = from === 'en' || to === 'en' ? [{from,to}] : [{from,to:'en'}, {from:'en',to}];
        await translationCall(work, 'initialize', [{useNativeIntGemm:false}]);
        const buffer = async path => (await requireFile(path, signal)).arrayBuffer();
        for (const pair of models) {
            const record = registry.find(r => r.fromLang === pair.from && r.toLang === pair.to);
            if (!record) throw Error('Par de idiomas fuera del paquete');
            const arrays = await Promise.all([record.model, record.lexicon, ...record.vocabs].map(buffer));
            const [model, shortlist, ...vocabs] = arrays;
            await translationCall(work, 'loadTranslationModel', [pair, {model, shortlist, vocabs}], arrays);
        }
        const result = await translationCall(work, 'translate', [{models, texts:[{text, html:false, qualityScores:false}]}]);
        if (work === translation) bridge.translated(id, true, result[0].target.text);
    } catch (error) {
        if (work === translation) bridge.translated(id, false, String(error));
    } finally {
        if (work === translation) stopTranslation(id);
    }
}

window.offline = {translate, stopTranslation};
bridge.ready();
