// Two interlocking arcs with reproducible jitter. Distances use canvas coordinates.
(() => {
  const canvas = document.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const buttons = document.querySelectorAll('.choices button');
  const points = [];
  let seed = 110714124;
  function jitter() {
    seed = seed * 16807 % 2147483647;
    return seed / 2147483647 - 0.5;
  }
  for (let group = 0; group < 2; group++) {
    for (let i = 0; i < 39; i++) {
      const angle = Math.PI * i / 38;
      const x = 348 + 218*Math.cos(angle) + 100*jitter();
      const y = 303 - 193*Math.sin(angle) + 94*jitter();
      points.push(group ? [1000-x,512-y,1] : [x,y,0]);
    }
  }
  // Cache the nearest labels so each change of k reuses the same grid.
  const grid = [];
  for (let y = 8; y < 512; y += 16) {
    for (let x = 12; x < 1000; x += 16) {
      const nearby = points.map(([px,py,c]) => [(px-x)**2+(py-y)**2,c]);
      nearby.sort((a,b) => a[0]-b[0]);
      grid.push({x,y,labels:nearby.slice(0,15).map(pair=>pair[1])});
    }
  }
  function draw(k) {
    ctx.clearRect(0,0,1000,512);
    const colors = ['#184cd6','#fc693e'];
    for (const {x,y,labels} of grid) {
      const group = Number(labels.slice(0,k).reduce((a,b)=>a+b,0) > k/2);
      const r = Math.hypot((x-500)/505,(y-256)/280);
      ctx.globalAlpha = Math.min(.56,Math.max(0,1.1-r)*2);
      ctx.fillStyle = colors[group];
      ctx.beginPath();
      ctx.arc(x,y,3.6,0,Math.PI*2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = '#eaf4ff';
    ctx.lineWidth = 3;
    for (const [x,y,group] of points) {
      ctx.fillStyle = colors[group];
      ctx.beginPath();
      if (group) {
        ctx.moveTo(x,y-14); ctx.lineTo(x+14,y);
        ctx.lineTo(x,y+14); ctx.lineTo(x-14,y); ctx.closePath();
      } else ctx.arc(x,y,12,0,Math.PI*2);
      ctx.stroke();
      ctx.fill();
    }
    canvas.setAttribute('aria-label', 'KNN with '+k+' nearest neighbors. Small dots show the predicted class around blue circles and orange diamonds.');
  }
  buttons.forEach(button => button.addEventListener('click', () => {
    buttons.forEach(b => b.setAttribute('aria-pressed',String(b===button)));
    draw(Number(button.textContent));
  }));
  draw(3);
})();
