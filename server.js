const express = require('express');
const fetch   = require('node-fetch');

const app  = express();
const PORT = process.env.PORT || 3000;

// ── CORS manuel ──────────────────────────────────────────────────────────
app.use((req, res, next) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
  if (req.method === 'OPTIONS') return res.sendStatus(204);
  next();
});

app.use(express.json({ limit: '20mb' }));

// ── Santé ────────────────────────────────────────────────────────────────
app.get('/', (_req, res) => res.json({ status: 'ok', service: 'LCR-IA-Proxy' }));

// ── Génération ───────────────────────────────────────────────────────────
app.post('/generate', async (req, res) => {
  const { prompt, negative_prompt, image, mask_image } = req.body;

  const hf_key = process.env.HF_KEY;
  if (!hf_key) return res.status(500).json({ error: 'Clé HF_KEY non configurée sur le serveur.' });
  if (!image || !mask_image) return res.status(400).json({ error: 'Image ou masque manquant.' });

  const HF_URL = 'https://api-inference.huggingface.co/models/runwayml/stable-diffusion-inpainting';

  let hfRes;
  try {
    hfRes = await fetch(HF_URL, {
      method : 'POST',
      headers: {
        Authorization     : `Bearer ${hf_key}`,
        'Content-Type'    : 'application/json',
        'X-Wait-For-Model': 'true',
      },
      body: JSON.stringify({
        inputs: prompt,
        parameters: {
          negative_prompt,
          image,
          mask_image,
          num_inference_steps: 40,
          guidance_scale      : 8.5,
          strength            : 0.90,
          width               : 512,
          height              : 512,
        },
      }),
    });
  } catch (netErr) {
    return res.status(502).json({ error: 'Erreur réseau : ' + netErr.message });
  }

  if (hfRes.status === 503) {
    let body = {};
    try { body = await hfRes.json(); } catch (_) {}
    return res.status(503).json({ error: 'Modèle en chargement.', estimated_time: body.estimated_time || 30 });
  }
  if (hfRes.status === 401 || hfRes.status === 403) {
    return res.status(401).json({ error: 'Clé API invalide ou expirée.' });
  }
  if (!hfRes.ok) {
    let body = {};
    try { body = await hfRes.json(); } catch (_) {}
    return res.status(hfRes.status).json({ error: body.error || `Erreur HF ${hfRes.status}` });
  }

  const buffer = await hfRes.arrayBuffer();
  const b64    = Buffer.from(buffer).toString('base64');
  res.json({ image: b64 });
});

app.listen(PORT, () => console.log(`✓ LCR-IA-Proxy démarré sur le port ${PORT}`));
