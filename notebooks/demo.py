import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="Visual Servoing live demo", css_file="demo.css")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    from vs_evaluation.bench_detectors import PROMPTS
    from vs_evaluation.demo import Demo
    # All six objects of the world: the four lab targets and the two added ones (water bottle,
    # metal can), with their description and trap prompts
    from vs_evaluation.run_eval import ALL_HARD_PROMPTS as HARD_PROMPTS
    from vs_evaluation.run_eval import ALL_TARGETS as TARGETS
    return Demo, HARD_PROMPTS, PROMPTS, TARGETS, mo, pd


@app.cell
def _(mo):
    mo.md(r"""
    # Visual Servoing with Foundation Models: live demo
    Group C (Bitsch, Stix, Zhou), track FM. Lichtblick shows robot and camera next to it:
    [localhost:8081](http://localhost:8081/?ds=foxglove-websocket&ds.url=ws://localhost:8766)

    **Text prompt → foundation model finds the target → SAM 2 tracks it between model calls →
    image features (centre, area, orientation) → IBVS → joint velocities.**
    The simulation's ground truth only feeds the numbers shown here, never the controller.
    """)
    return


@app.cell
def _(Demo, mo):
    from vs_evaluation.demo_server import DemoClient
    demo = Demo('vs_demo_notebook')
    # The live demo runs in the demo server (vs-demo container), the same backend the Lichtblick
    # panel drives; this notebook only sends requests to it. The Advanced part below uses its
    # own Demo for single steps and plots
    server = DemoClient(demo)
    # Bumped after every action, so status card and session table refresh
    get_tick, set_tick = mo.state(0)
    return demo, get_tick, server, set_tick


@app.cell
def _():
    # VLMs (local or cloud) are offered only if the VLM endpoint serves them; without one the demo
    # runs with the detectors alone (README, "Attaching a VLM")
    # Every model list: name, parameters, measured time per call on our RTX 3080 Ti
    from vs_evaluation.model_advisor import by_key, menu, menu_label, served_models
    served = served_models()
    return by_key, menu, menu_label, served


@app.cell
def _(TARGETS, by_key, menu, menu_label, mo, served):
    # The live demo in three choices; everything else is under "Advanced" further down
    simple_model = mo.ui.radio(
        options=menu(['dino_tiny', 'gemma4_e4b', 'qwen4_35b', 'opus55', 'astra63'], served),
        value=menu_label(by_key('dino_tiny')), label='**1. Model**')
    simple_target = mo.ui.dropdown(
        options={('water bottle (transparent)' if _t == 'water_bottle' else _p): _t
                 for _t, (_p, _) in TARGETS.items()},
        value='blue box', label='target')
    # Disturbances, applied as soon as a slider is released (as in the evaluation)
    simple_occlusion = mo.ui.slider(0, 0.6, step=0.1, value=0, label='occlusion of the target',
                                    show_value=True)
    simple_light = mo.ui.slider(0.1, 1.5, step=0.1, value=1.0, label='light', show_value=True)
    # Two modes: a lab object with a catalogue prompt, or free text without an object
    simple_mode = mo.ui.radio(options={'lab object': 'lab', 'free text': 'free'},
                              value='lab object', label='**2. Mode**')
    simple_kind = mo.ui.radio(options={
        'plain: name and colour': 'plain',
        'description: neither name nor colour': 'description',
        'trap: an object that is not there': 'trap',
    }, value='plain: name and colour', label='prompt')
    simple_custom = mo.ui.text(placeholder='e.g. the thing you could drink from',
                               label='describe anything', full_width=True)
    btn_run = mo.ui.run_button(label='3. Run: find the target, then servo', kind='success')
    btn_overview = mo.ui.run_button(label='Above objects: camera over all six')
    return (btn_overview, btn_run, simple_custom, simple_kind, simple_light, simple_mode,
            simple_model, simple_occlusion, simple_target)


@app.cell
def _(mo, server, set_tick, simple_model):
    # Choosing a model loads it in the demo server; anything but a local VLM frees the local VLM
    _name, _model = simple_model.value
    with mo.status.spinner(title=f'loading {_model or _name} ...'):
        _kind, _text = server.request('model', detector=_name, model=_model)
    set_tick(lambda t: t + 1)
    mo.stop(_kind == 'error', mo.callout(mo.md(f'**{_text}**'), kind='warn'))
    return


@app.cell
def _(server, set_tick, simple_light, simple_occlusion, simple_target):
    # Occluder over the chosen target and light level; both stay until changed here
    server.request('disturb', target=simple_target.value, occlusion=simple_occlusion.value,
                   light=simple_light.value)
    set_tick(lambda t: t + 1)
    return


@app.cell
def _(HARD_PROMPTS, TARGETS, simple_custom, simple_kind, simple_mode, simple_target):
    _t, _kind = simple_target.value, simple_kind.value
    if simple_mode.value == 'free':
        run_prompt = simple_custom.value.strip()
    elif _kind == 'plain':
        run_prompt = TARGETS[_t][0]
    else:
        run_prompt = next(_p for _tt, _p, _lvl in HARD_PROMPTS if _tt == _t and _lvl == _kind)
    return (run_prompt,)


@app.cell
def _(btn_overview, btn_run, mo, run_prompt, simple_custom, simple_kind, simple_light,
      simple_mode, simple_model, simple_occlusion, simple_target):
    _free = simple_mode.value == 'free'
    _expect = {
        'plain': 'the model finds the target, SAM 2 tracks it, IBVS servos the arm onto it',
        'description': 'only a model that understands the description finds the target',
        'trap': ('right answer: nothing found, the robot does not move. A detector tends to '
                 'return the closest match instead'),
        'free': ('no object chosen: the arm goes above all objects and the model searches '
                 'them for your words, then the arm servos onto what it found. On one of the six '
                 'objects the ground-truth error is shown, elsewhere (e.g. the ArUco marker) '
                 'only the feature error'),
    }['free' if _free else simple_kind.value]
    _controls = [simple_mode] + ([simple_custom] if _free else [simple_target, simple_kind])
    mo.vstack([
        mo.md('## Live demo'),
        mo.hstack([simple_model, mo.vstack(_controls),
                   mo.vstack([mo.md('**Disturbance**'), simple_occlusion, simple_light])],
                  justify='start', gap=4),
        mo.md((f'Prompt sent to the model: **"{run_prompt}"**  \n' if run_prompt else '')
              + f'*Expected:* {_expect}.'),
        mo.hstack([btn_run, btn_overview], justify='start'),
        mo.md('*Run = drive to the reference view, let the model find the target, capture that '
              'view as the reference, move to start S2 (5 cm, 30 deg off), servo back. '
              'The same controls are in the Lichtblick panel; both drive the demo server.*'),
    ])
    return


@app.cell
def _(btn_run, mo, run_prompt, server, set_tick, simple_kind, simple_mode, simple_target):
    mo.stop(not btn_run.value or not run_prompt)
    with mo.status.spinner(title=f'"{run_prompt}": model, reference, start, servo ...'):
        if simple_mode.value == 'free':  # no object: the model searches all objects
            _kind, _text = server.request('run', prompt=run_prompt)
        else:
            _kind, _text = server.request('run', target=simple_target.value, prompt=run_prompt,
                                          trap=simple_kind.value == 'trap')
    set_tick(lambda t: t + 1)
    _trap = simple_mode.value == 'lab' and simple_kind.value == 'trap'
    _style = {'servo': 'success', 'none': 'success' if _trap else 'warn',
              'trap': 'danger', 'error': 'danger'}
    mo.callout(mo.md(f'**{_text}**'), kind=_style.get(_kind, 'info'))
    return


@app.cell
def _(btn_overview, mo, server, set_tick):
    mo.stop(not btn_overview.value)
    with mo.status.spinner(title='moving above all objects ...'):
        _kind, _text = server.request('overview')
    set_tick(lambda t: t + 1)
    mo.callout(mo.md(f'**{_text}**'), kind='danger' if _kind == 'error' else 'info')
    return


@app.cell
def _(mo):
    # The demo server's state, also when the run was started from Lichtblick
    status_refresh = mo.ui.refresh(options=['1s', '2s'], default_interval='2s', label='status')
    return (status_refresh,)


@app.cell
def _(get_tick, mo, server, status_refresh):
    get_tick()
    status_refresh
    _s = server.poll(0.05)
    _hist = _s.get('history') or []
    _last = _hist[-1] if _hist else None
    _result = ('-' if _last is None else
               f'{"✅" if _last["success"] else "❌"} {_last["pos error [mm]"]} mm')
    mo.vstack([
        mo.hstack([mo.md('## Status'), status_refresh], justify='space-between'),
        mo.hstack([
            mo.stat(_s.get('model') or '-', label='foundation model', bordered=True),
            mo.stat(_s.get('target') or '-', label='target', bordered=True),
            mo.stat(_s.get('disturbance') or '-', label='disturbance', bordered=True),
        ], widths='equal'),
        mo.hstack([
            mo.stat('running' if _s.get('busy') else (_s.get('text') or 'no demo server'),
                    label='demo server', bordered=True),
            mo.stat(_result, label='last servo run', bordered=True),
            mo.stat(f'{sum(bool(r["success"]) for r in _hist)}/{len(_hist)}',
                    label='successful runs', bordered=True),
        ], widths='equal'),
    ])
    return


@app.cell
def _(mo):
    trace_refresh = mo.ui.refresh(options=['1s', '2s', '5s'], default_interval='2s',
                                  label='model trace')
    return (trace_refresh,)


@app.cell
def _(demo, mo):
    # The model trace comes from a small web server in this kernel (Demo.serve_trace), so it keeps
    # updating while the Run cell is busy, in step with Lichtblick. No UI element in here:
    # a cell that references one re-runs on every tick and would reload the frame
    _port = demo.serve_trace(css=(mo.notebook_dir() / 'demo.css').read_text())
    mo.vstack([
        mo.md('## What the model sees, thinks and answers'),
        mo.md('The latest model call in full: the camera image and prompt the pipeline sends, the '
              'model\'s reasoning (Gemma 4 thinks out loud; Grounding DINO shows its scored '
              'candidates), the raw answer, and what the pipeline does with it. Below, the '
              'history newest first: calls in a row with the same answer are counted, not '
              'repeated.'),
        mo.Html(f'<iframe src="http://localhost:{_port}/" title="model trace" '
                'style="width: 100%; height: 720px; border: 0;"></iframe>'),
    ])
    return


@app.cell
def _(demo, mo, trace_refresh):
    # Takes in new model calls while no other cell runs (a running cell spins the node itself)
    trace_refresh.value
    demo.spin_for(0.2)
    mo.hstack([mo.md('*new model calls are taken in every*'), trace_refresh], justify='end')
    return


@app.cell
def _(mo):
    flow_refresh = mo.ui.refresh(options=['1s', '2s', '5s'], default_interval='5s',
                                 label='live pipeline')
    return (flow_refresh,)


@app.cell
def _(demo, flow_refresh, mo):
    flow_refresh.value
    demo.spin_for(0.3)  # take in the latest messages
    mo.vstack([
        mo.hstack([mo.md('## Pipeline, live'), flow_refresh],
                  justify='space-between'),
        demo.flow(),
        mo.md('*During a servo run the diagram updates in the run\'s output below.*'),
    ])
    return


@app.cell
def _(TARGETS, mo):
    target = mo.ui.dropdown(options=list(TARGETS), value='blue_box', label='target')
    start = mo.ui.dropdown(
        options={'S1 translation': 1, 'S2 rotation 30 deg': 2, 'S3 combined': 3,
                 'S4 far (+20 cm)': 4, 'S5 tilted': 5, 'S6 rotation 90 deg': 6,
                 'S7 rotation 170 deg': 7, 'S8 close (-5 cm)': 8},
        value='S2 rotation 30 deg', label='start configuration')
    return start, target


@app.cell
def _(PROMPTS, mo, target):
    # Recreated when the target changes; a typed prompt wins over the preset
    _levels = PROMPTS[target.value]
    prompt_preset = mo.ui.dropdown(
        options={f'{_lvl}: {_txt}': _txt for _lvl, _txt in _levels.items()},
        value=f'attribute: {_levels["attribute"]}', label='prompt preset')
    prompt_custom = mo.ui.text(placeholder='... or type your own prompt', full_width=True)
    return prompt_custom, prompt_preset


@app.cell
def _(prompt_custom, prompt_preset):
    servo_prompt = prompt_custom.value.strip() or prompt_preset.value
    return (servo_prompt,)


@app.cell
def _(by_key, menu, menu_label, mo, served):
    btn_reference = mo.ui.run_button(label='1 reference pose + detect')
    btn_capture = mo.ui.run_button(label='2 capture reference')
    btn_start = mo.ui.run_button(label='3 go to start')
    btn_servo = mo.ui.run_button(label='4 servo', kind='success')
    btn_lost = mo.ui.run_button(label='safe-stop test', kind='danger')
    occlusion = mo.ui.slider(0, 0.6, step=0.1, value=0.3, label='occlusion', show_value=True)
    light = mo.ui.slider(0.1, 1.5, step=0.1, value=0.3, label='light', show_value=True)
    btn_occlude = mo.ui.run_button(label='add occluder')
    btn_light = mo.ui.run_button(label='set light')
    btn_clear = mo.ui.run_button(label='clear disturbances')
    gz_gui = mo.ui.switch(value=False, label='Gazebo GUI window (the lab world; costs GPU)')
    # label -> (detector, model): the models of the final comparison. VLMs go through
    # scripts/vlm_gateway.py on the host, which starts llama-server (Qwen, Gemma with thinking)
    # or the CLI shim (Opus, Astra) on demand; the first load of a local VLM takes up to 2 min
    model_choice = mo.ui.dropdown(
        options=menu(['dino_tiny', 'dino_base', 'owlv2', 'florence2', 'yolo_world',
                      'locate_anything', 'gemma4_e4b', 'qwen4_35b', 'opus55', 'astra63', 'sol62',
                      'astra62'],
                     served),
        value=menu_label(by_key('dino_tiny')), label='foundation model')
    btn_model = mo.ui.run_button(label='load model')
    # Stops llama-server: frees VRAM and RAM for Unity & co., the next VLM request reloads it
    btn_unload = mo.ui.run_button(label='unload local VLM', kind='warn')
    # SigLIP 2 checks every detector box against the prompt: try "purple bottle" with and without
    verifier_switch = mo.ui.switch(value=False, label='SigLIP box verifier')
    return (btn_capture, btn_clear, btn_light, btn_lost, btn_model, btn_occlude, btn_reference,
            btn_servo, btn_start, btn_unload, gz_gui, light, model_choice, occlusion,
            verifier_switch)


@app.cell
def _(btn_model, demo, mo, model_choice, set_tick):
    mo.stop(not btn_model.value)
    demo.set_detector(*model_choice.value)
    set_tick(lambda t: t + 1)
    return


@app.cell
def _(btn_unload, demo, mo, set_tick):
    mo.stop(not btn_unload.value)
    demo.unload_vlm()
    set_tick(lambda t: t + 1)
    return


@app.cell
def _(demo, set_tick, verifier_switch):
    demo.set_verifier('siglip' if verifier_switch.value else 'none')
    set_tick(lambda t: t + 1)
    return


@app.cell
def _(demo, gz_gui):
    demo.gazebo_gui(gz_gui.value)
    return


@app.cell
def _(btn_capture, btn_clear, btn_light, btn_lost, btn_model, btn_occlude, btn_reference,
      btn_servo, btn_start, btn_unload, gz_gui, light, mo, model_choice, occlusion,
      prompt_custom, prompt_preset, servo_prompt, start, target, verifier_switch):
    mo.accordion({'Advanced: step by step, all models, disturbances, safe stop': mo.vstack([
        gz_gui,
        mo.hstack([model_choice, btn_model, btn_unload, verifier_switch], justify='start'),
        mo.hstack([target, start, prompt_preset], justify='start'),
        prompt_custom,
        mo.md(f'Prompt for the next reference: **"{servo_prompt}"**'),
        mo.hstack([btn_reference, btn_capture, btn_start, btn_servo, btn_lost], justify='start'),
        mo.md('**Disturbances**'),
        mo.hstack([occlusion, btn_occlude, light, btn_light, btn_clear], justify='start'),
    ])})
    return


@app.cell
def _(mo, served):
    # Models for this computer: hardware check (GPU, RAM, CPU cores), where each model runs and,
    # if it does not, the next smaller option (fewer parameters or fewer bits); download, load,
    # and the CPU/GPU switch of the perception node
    from vs_evaluation import model_advisor as advisor
    hw = advisor.detect_hardware()
    rows = advisor.plan(hw, served)
    runnable = {advisor.menu_label(advisor.by_key(r['key'])): r['key'] for r in rows
                if r['runs here'] != 'no'}
    pick = mo.ui.multiselect(options=runnable, label='download')
    btn_download = mo.ui.run_button(label='download selected')
    use_model = mo.ui.dropdown(options=runnable, label='load one of them')
    devices = {'auto (GPU if there is one)': 'auto', 'CPU': 'cpu'}
    if hw['gpu']:
        devices['GPU (CUDA)'] = 'cuda'
    use_device = mo.ui.radio(options=devices, value='auto (GPU if there is one)', inline=True,
                             label='run on')
    btn_use = mo.ui.run_button(label='load')
    return advisor, btn_download, btn_use, hw, pick, rows, use_device, use_model


@app.cell
def _(advisor, btn_download, btn_use, hw, mo, pd, pick, rows, use_device, use_model):
    _gpu = (f'**{hw["gpu"]["name"]}**, {hw["gpu"]["vram_gb"]:g} GB' if hw['gpu'] else
            '**no NVIDIA GPU**: detectors run on the CPU, small VLMs slowly, large ones not '
            'at all')
    _table = pd.DataFrame([{**_r, 'downloaded': {True: 'yes', False: 'no', None: '-'}[
        advisor.is_present(advisor.by_key(_r['key']))]} for _r in rows]).drop(columns='key')
    mo.accordion({'Models for this computer: hardware check, CPU/GPU, download, load': mo.vstack([
        mo.md(f'GPU: {_gpu} · RAM: {hw["ram_gb"]} GB · CPU cores: {hw["cpu_cores"]}. '
              '*Runs here* says GPU, CPU, CPU (slow: tens of seconds per call, the tracker '
              'carries the loop in between) or no; then *smaller option* names the next '
              'model with fewer '
              'parameters or fewer bits that does run. GPU memory = weights at the precision used '
              'plus about 1 GB; CPU speeds are estimates except where the note says measured.'),
        _table,
        mo.hstack([pick, btn_download], justify='start'),
        mo.hstack([use_model, use_device, btn_use], justify='start'),
    ])})
    return


@app.cell
def _(advisor, btn_download, mo, pick):
    mo.stop(not btn_download.value or not pick.value)
    _done = []
    for _key in pick.value:
        _m = next(_o for _o in advisor.CATALOG if _o.key == _key)
        with mo.status.spinner(title=f'downloading {_m.label} ...'):
            try:
                _done.append(advisor.download(_m))
            except Exception as _e:  # one failed download must not stop the others
                _done.append(f'{_m.label}: failed ({_e})')
    mo.callout(mo.md('  \n'.join(_done)), kind='info')
    return


@app.cell
def _(advisor, btn_use, demo, mo, set_tick, use_device, use_model):
    mo.stop(not btn_use.value or not use_model.value)
    _m = advisor.by_key(use_model.value)
    with mo.status.spinner(title=f'loading {_m.label} on {use_device.value} ...'):
        _ok = demo.set_detector(_m.detector, _m.model,
                                device=None if _m.detector == 'vlm' else use_device.value)
    set_tick(lambda t: t + 1)
    mo.callout(mo.md(f'**{_m.label}** ready on {demo.device}' if _ok else
                     f'**{_m.label}** could not be loaded, see the status above'),
               kind='success' if _ok else 'danger')
    return


@app.cell
def _(btn_reference, demo, mo, servo_prompt, set_tick, target):
    mo.stop(not btn_reference.value)
    demo.reference(target.value, prompt=servo_prompt)
    set_tick(lambda t: t + 1)
    return


@app.cell
def _(btn_capture, demo, mo):
    mo.stop(not btn_capture.value)
    demo.capture_reference()
    return


@app.cell
def _(btn_start, demo, mo, set_tick, start):
    mo.stop(not btn_start.value)
    demo.go_start(start.value)
    set_tick(lambda t: t + 1)
    return


@app.cell
def _(btn_servo, demo, mo, set_tick):
    mo.stop(not btn_servo.value)
    demo.servo()
    demo.trajectories()
    set_tick(lambda t: t + 1)
    return


@app.cell
def _(btn_lost, demo, mo):
    mo.stop(not btn_lost.value)
    demo.servo(lose_after=3)
    return


@app.cell
def _(btn_clear, btn_light, btn_occlude, demo, light, mo, occlusion, set_tick):
    mo.stop(not (btn_occlude.value or btn_light.value or btn_clear.value))
    if btn_clear.value:
        demo.clear()
    if btn_occlude.value:
        demo.occlude(occlusion.value)
    if btn_light.value:
        demo.light(light.value)
    set_tick(lambda t: t + 1)
    return


@app.cell
def _(demo, get_tick, mo, pd, server):
    get_tick()
    # Live runs (demo server, also those from Lichtblick) and single steps from Advanced
    _rows = (server.status.get('history') or []) + demo.history
    mo.stop(not _rows)
    _h = pd.DataFrame(_rows)
    mo.vstack([
        mo.md(f'## Servoing quality: {int(_h.success.sum())}/{len(_h)} with the '
              f'error reduced by more than 90 %'),
        _h,
    ])
    return


@app.cell
def _(mo):
    prompt_list = mo.ui.text_area(
        value=('box\nblue box\nblue carton\nthe flat rectangular object\nyellow sphere\n'
               'purple bottle'),
        rows=6, label='prompt list')
    btn_compare = mo.ui.run_button(label='compare prompts')
    free_prompt = mo.ui.text(value='the object between the can and the ball', label='free prompt',
                             full_width=True)
    btn_free = mo.ui.run_button(label='try it')
    mo.accordion({'Prompt comparison: same view, different wording': mo.vstack([
        mo.md('One prompt per line; objects that are not in the scene show false positives. '
              'The servo prompt is set again afterwards.'),
        mo.hstack([mo.vstack([prompt_list, btn_compare]), mo.vstack([free_prompt, btn_free])],
                  widths=[1, 1]),
    ])})
    return btn_compare, btn_free, free_prompt, prompt_list


@app.cell
def _(btn_compare, demo, mo, prompt_list):
    mo.stop(not btn_compare.value)
    demo.compare_prompts([_p.strip() for _p in prompt_list.value.splitlines() if _p.strip()])
    return


@app.cell
def _(btn_free, demo, free_prompt, mo):
    mo.stop(not btn_free.value)
    demo.prompt(free_prompt.value)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Results of the automated evaluation
    Unattended runs over 4 targets × 8 start configurations (`scripts/run_campaign.py`).
    **Visual servoing:** success = converged and position and rotation error reduced by more
    than 90 % (ground truth, as in ViT-VS, IROS 2025); the variable is the tracker that bridges
    the model calls.
    """)
    return


@app.cell
def _(pd):
    _runs = {'DINO + SAM 2': 'final_v3_quick/main_dino_sam2',
             'DINO + CSRT': 'final_v3_quick/main_dino_csrt'}
    _rows = []
    for _name, _folder in _runs.items():
        _df = pd.read_csv(f'/root/vs_data/eval/{_folder}/summary.csv')
        for _target, _g in _df.groupby('target'):
            _rows.append({'config': _name, 'target': _target,
                          'success': f'{_g.success.sum()}/{len(_g)}',
                          'median error [mm]': round(_g.final_pos_err_m.median() * 1000, 2),
                          'median time [s]': round(_g.conv_time_s.median(), 1)})
    pd.DataFrame(_rows).pivot(index='target', columns='config',
                              values=['success', 'median error [mm]', 'median time [s]'])
    return


@app.cell
def _(mo, pd):
    _d = pd.read_csv('/root/vs_data/eval/final_v3_quick/main_dino_sam2/summary.csv')
    _p = _d.pivot_table(index='target', columns='start', values='success', aggfunc='max')
    _p.columns = [f'S{_c}' for _c in _p.columns]
    mo.vstack([
        mo.md('Per start configuration (DINO + SAM 2, 1 = success):'),
        _p.reset_index(),
    ])
    return


@app.cell
def _(mo, pd):
    # Final campaign (start pose 1 for the model comparison; benchmark on 4 frames)
    _camp = '/root/vs_data/eval/final_v3_quick'
    _nice = {'grounding_dino': 'Grounding DINO tiny', 'grounding_dino_base': 'Grounding DINO base',
             'owlv2': 'OWLv2', 'qwen4_35b': 'Qwen 4 35B-A3B', 'gemma4_e4b_gguf': 'Gemma 4 E4B',
             'yolo_world': 'YOLO-World', 'florence2': 'Florence-2',
             'locate_anything': 'LocateAnything-3B', 'opus55': 'Claude Opus 5.5',
             'astra63': 'GPT-6.3 Astra'}
    try:
        _b = pd.read_csv(f'{_camp}/bench/results.csv')
        _b['detector'] = _b.detector.map(lambda _k: _nice.get(_k, _k))
        _pos = _b[~_b.level.isin(['negative', 'trap'])]
        _t = _pos.pivot_table(index='detector', columns='level', values='correct', aggfunc='mean')
        for _lvl, _col in [('negative', 'false positives (absent object)'),
                           ('trap', 'false positives (trap)')]:
            if (_b.level == _lvl).any():
                _t[_col] = _b[_b.level == _lvl].groupby('detector').false_positive.mean()
        _t['median latency [s]'] = _b.groupby('detector').latency_s.median()
        _table = _t.round(2).reset_index()
    except FileNotFoundError:
        _table = mo.md('*benchmark of the final campaign not found*')
    _figs = [mo.image(f'figures/{_f}.png') for _f in
             ['detectors_closed_loop', 'detectors_hard_prompts', 'bench_tradeoff']]
    mo.vstack([
        mo.md('**Foundation-model part** (start pose 1, small n: a direction, not a '
              'ranking). Offline localisation without tracker, correct = IoU ≥ 0.5 with the '
              'projected ground-truth box:'),
        _table,
        mo.md('Closed loop (model finds the target, SAM 2 tracks, IBVS servos), standard and '
              'hard prompts, and quality against inference time:'),
        *_figs,
    ])
    return


if __name__ == "__main__":
    app.run()
