const express = require('express');
const { spawn } = require('child_process');
const path = require('path');

const app  = express();
const PORT = 3000;

app.use(express.json());
app.use(express.static('public'));

// Path to python inside venv
const PYTHON = path.join(__dirname, 'venv', 'bin', 'python3');
const SCRIPT = path.join(__dirname, 'python', 'svd_engine.py');

// ── Helper: run python and stream JSON lines back as Server-Sent Events ──
function runPython(args, res) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders();

    const proc = spawn(PYTHON, [SCRIPT, ...args]);

    proc.stdout.on('data', (data) => {
        data.toString().split('\n').filter(l => l.trim()).forEach(line => {
            try { res.write(`data: ${JSON.stringify(JSON.parse(line))}\n\n`); } catch (_) {}
        });
    });

    proc.stderr.on('data', (data) => {
        const msg = data.toString().trim();
        if (msg) {
            res.write(`data: ${JSON.stringify({ log: '[stderr] ' + msg })}\n\n`);
        }
    });

    proc.on('close', (code) => {
        res.write(`data: ${JSON.stringify({ done: true, exit_code: code })}\n\n`);
        res.end();
    });

    proc.on('error', (err) => {
        res.write(`data: ${JSON.stringify({ error: err.message, done: true })}\n\n`);
        res.end();
    });
}

// ── Routes ──

// Serve research paper PDF directly
app.get('/paper', (req, res) => res.sendFile(path.join(__dirname, 'research_paper_new.pdf')));

// Phase 1 — Dataset exploration
app.get('/api/explore', (req, res) => runPython(['explore'], res));

// Deep analysis
app.get('/api/deep_analysis', (req, res) => runPython(['deep_analysis'], res));

// Phase 3 — SVD Training (uses u1.base)
app.get('/api/train', (req, res) => {
    const k = req.query.k || 20;
    runPython(['train', k], res);
});

// Phase 4 — Evaluation: MAE on u1.test
app.get('/api/evaluate', (req, res) => {
    const k = req.query.k || 20;
    runPython(['evaluate', k], res);
});

// Phase 4b — MAE vs k curve (for chart, longer running)
app.get('/api/mae_curve', (req, res) => runPython(['mae_curve'], res));

// Phase 5 — Single movie recommendations
app.get('/api/recommend', (req, res) => {
    const movie = req.query.movie || 'Star Wars';
    const top_n = req.query.top_n || 10;
    runPython(['recommend', movie, top_n], res);
});

// Phase 5 — Multi-movie recommendations (pipe-separated titles)
app.get('/api/recommend-multi', (req, res) => {
    const movies = req.query.movies || 'Star Wars';
    const top_n  = req.query.top_n  || 12;
    runPython(['recommend_multi', movies, top_n], res);
});

// Demo presets — curated movie sets for quick demos
app.get('/api/demo-sets', (req, res) => runPython(['get_demo_sets'], res));

// Autocomplete — all movie titles
app.get('/api/movie-list', (req, res) => runPython(['get_movie_list'], res));

// Health check
app.get('/api/health', (req, res) => res.json({ status: 'ok', port: PORT }));

app.listen(PORT, () => {
    console.log(`\n🎬 SVD Movie Lab (Sarwar et al. 2000) → http://localhost:${PORT}\n`);
});