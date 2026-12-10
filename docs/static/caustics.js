/* Water light for the project page: a caustic net drawn live in WebGL.
   Colours come from the page's tokens; the light pauses off screen and holds one still frame under reduced motion. */
(function () {
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');

  function tokenRGB(name) {
    var probe = document.createElement('canvas');
    probe.width = probe.height = 1;
    var ctx = probe.getContext('2d');
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    ctx.fillRect(0, 0, 1, 1);
    var d = ctx.getImageData(0, 0, 1, 1).data;
    return [d[0] / 255, d[1] / 255, d[2] / 255];
  }

  var vert = 'attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }';
  var frag = [
    'precision mediump float;',
    'uniform vec2 res; uniform float t; uniform vec3 shade; uniform vec3 shade2; uniform vec3 light; uniform vec3 warm; uniform vec3 cool;',
    'float net(vec2 q, float time){',
    '  for (int k = 0; k < 5; k++) {',
    '    float fk = float(k);',
    '    q += 0.42 * vec2(sin(q.y * 1.17 + time * 0.52 + fk * 1.3), cos(q.x * 1.03 - time * 0.46 + fk * 2.1));',
    '  }',
    '  float f = sin(q.x) * sin(q.y);',
    '  return exp(-abs(f) * 16.0);',
    '}',
    'void main(){',
    '  vec2 uv = gl_FragCoord.xy / res.y * 11.0;',
    '  float time = t * 0.5;',
    '  float g = net(uv + vec2(0.012, 0.0), time);',
    '  float r = net(uv - vec2(0.03, 0.0), time);',
    '  float b = net(uv + vec2(0.05, 0.01), time);',
    '  vec3 base = mix(shade2, shade, 0.65 + 0.35 * sin(uv.y * 0.6 + time * 0.2));',
    '  vec3 col = base;',
    '  col = mix(col, light, clamp(g * 0.85, 0.0, 1.0));',
    '  col += (r - g) * 0.12 * warm + (b - g) * 0.12 * cool;',
    '  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);',
    '}'
  ].join('\n');

  function start(canvas) {
    var gl = canvas.getContext('webgl', { antialias: false, premultipliedAlpha: false });
    if (!gl) { canvas.remove(); return; }
    function sh(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
    var prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, vert));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, frag));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { canvas.remove(); return; }
    gl.useProgram(prog);
    var buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    var loc = gl.getAttribLocation(prog, 'p');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    var u = {};
    ['res', 't', 'shade', 'shade2', 'light', 'warm', 'cool'].forEach(function (n) { u[n] = gl.getUniformLocation(prog, n); });
    gl.uniform3fv(u.shade, tokenRGB('--color-shade'));
    gl.uniform3fv(u.shade2, tokenRGB('--color-shade-2'));
    gl.uniform3fv(u.light, tokenRGB('--color-light'));
    gl.uniform3fv(u.warm, tokenRGB('--spec-1'));
    gl.uniform3fv(u.cool, tokenRGB('--spec-4'));

    var dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    function size() {
      var w = Math.max(1, Math.round(canvas.clientWidth * dpr));
      var h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h); }
      gl.uniform2f(u.res, w, h);
    }
    var seed = Math.random() * 40;
    function draw(ms) { size(); gl.uniform1f(u.t, seed + ms / 1000); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }

    var running = false, visible = false, raf = 0;
    function loop(ms) { draw(ms); raf = running ? requestAnimationFrame(loop) : 0; }
    function update() {
      var want = visible && !reduce.matches && !document.hidden;
      if (want && !running) { running = true; raf = requestAnimationFrame(loop); }
      if (!want) { running = false; if (raf) cancelAnimationFrame(raf); raf = 0; }
    }
    draw(0);
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; update(); }).observe(canvas);
    document.addEventListener('visibilitychange', update);
    reduce.addEventListener('change', function () { update(); if (reduce.matches) draw(0); });
    window.addEventListener('resize', function () { if (!running) draw(0); });
  }

  document.querySelectorAll('canvas.light').forEach(start);
})();
