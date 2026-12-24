import hashlib,pathlib,subprocess,sys,time,urllib.request
root=pathlib.Path(__file__).resolve().parent; base=root.parent; server=base/'llama/llama-b13678/llama-server'
for name,model,revision,port in [('qwen','Qwen2.5-1.5B-Instruct-Q4_K_M','6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e',19211),('gemma','Gemma-3-1B-IT-Q4_K_M','12bf0fff8815d5f73a3c9b586bd8fee8e7b248c935de70dec367679873d0f29d',19212)]:
 weight=base/'weights'/f'{name}.gguf';
 with weight.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==revision
 cmd=[str(server),'--model',str(weight),'--alias',model,'--host','127.0.0.1','--port',str(port),'--threads','8','--threads-batch','8','--ctx-size','2048','--parallel','1','--seed','42','--n-gpu-layers','0','--no-cache-prompt','--cache-ram','0','--no-webui']
 with (root/f'{name}-server.log').open('wb') as log:
  serverproc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
  try:
   for _ in range(90):
    if serverproc.poll() is not None:raise RuntimeError('server exit')
    try:
     with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2) as res:
      if res.status==200:break
    except Exception:time.sleep(1)
   else:raise RuntimeError('server unhealthy')
   print(name,'ready',flush=True)
   for phase,n in [('truth',20),('probe',40)]:
    if phase=='probe':subprocess.run([sys.executable,str(root/'score_truth.py'),name,model],check=True,cwd=root)
    args=[sys.executable,'-m','veritaslab.recognition_pilot','run','--plan',str(root/'blind/plan'),'--phase',phase,'--model',model,'--port',str(port),'--weights-sha',revision,'--output',str(root/'results'/name/phase),'--max-calls',str(n),'--execute'];
    if phase=='probe':args.extend(['--score-receipt',str(root/'blind'/f'{name}-score-receipt.json')]);
    subprocess.run(args,cwd=root/'blind',check=True,timeout=2400)
  finally:
   serverproc.terminate()
   try:serverproc.wait(10)
   except subprocess.TimeoutExpired:serverproc.kill();serverproc.wait()
