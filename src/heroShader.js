export function startHeroShader(canvas) {
    const gl = canvas.getContext("webgl", {
    antialias: false,
    depth: false,
    alpha: false
    });

    if (!gl) {
    canvas.style.display = "none";
    return;
    }

    const controller = new AbortController();
    const listenerOptions = { signal: controller.signal };
    const hero = canvas.parentElement;

    // Shader settings
    const settings = {
        speed: 1,
        intensity: 0.85,
        scale: 1,
        interactive: true
    };

    // MindCare AI colour palette
    const baseColor = [0.035, 0.075, 0.085];
    const accentColor = [0.30, 0.76, 0.57];
    const inkColor = [0.75, 0.91, 0.83];

    const vertexShaderSource = `
        attribute vec2 position;

        void main() {
            gl_Position = vec4(position, 0.0, 1.0);
        }
    `;

    const fragmentShaderSource = `
        precision highp float;

        uniform vec3 base;
        uniform vec3 accent;
        uniform vec3 ink;

        uniform vec4 view;
        uniform vec4 field;

        vec2 hash(vec2 p) {
            vec3 q = fract(
                p.xyx * vec3(0.1031, 0.103, 0.0973)
            );

            q += dot(q, q.yzx + 33.33);

            return fract((q.xx + q.yz) * q.zy) * 2.0 - 1.0;
        }

        float noise(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);

            vec2 u = f * f * f *
                (f * (f * 6.0 - 15.0) + 10.0);

            vec2 e = vec2(1.0, 0.0);

            return mix(
                mix(
                    dot(hash(i), f),
                    dot(hash(i + e), f - e),
                    u.x
                ),
                mix(
                    dot(hash(i + e.yx), f - e.yx),
                    dot(hash(i + 1.0), f - 1.0),
                    u.x
                ),
                u.y
            );
        }

        float fbm(vec2 p) {
            float sum = 0.0;

            for (int i = 0; i < 4; i++) {
                sum += 0.5 * pow(0.45, float(i)) * noise(p);

                p = mat2(1.6, 1.2, -1.2, 1.6) * p
                    + vec2(3.1, 1.7);
            }

            return sum;
        }

        void main() {

            vec2 uv = (
                gl_FragCoord.xy - 0.5 * view.xy
            ) / min(view.x, view.y);

            vec2 d = uv - view.zw;

            float near = field.w * exp(-dot(d, d) * 5.0);
            float t = field.x * 0.04;

            vec2 p = (uv - d * near * 0.5) * 0.85 / field.y;

            vec2 q = vec2(
                fbm(p + vec2(0.0, t)),
                fbm(p + vec2(5.2, 1.3) - t)
            );

            vec2 r = vec2(
                fbm(p + 3.0 * q + vec2(1.7, 9.2) + 0.6 * t),
                fbm(p + 3.0 * q + vec2(8.3, 2.8) - 0.5 * t)
            );

            float v = clamp(
                0.5 + 1.8 * fbm(p + 2.4 * r),
                0.0,
                1.0
            );

            float lift = v + 0.9 * (length(r) - 0.15);

            float light = smoothstep(
                0.35,
                0.7,
                dot(base, vec3(0.2126, 0.7152, 0.0722))
            );

            vec3 shade = mix(
                base * 0.7,
                mix(base, ink, 0.08),
                light
            );

            vec3 color = mix(
                shade,
                mix(base, accent, mix(0.12, 0.08, light)),
                smoothstep(0.2, 0.8, v)
            );

            float halo = pow(smoothstep(0.3, 1.0, lift), 2.0);
            float core = pow(smoothstep(0.7, 1.05, lift), 2.0);

            float glow = (
                halo + core
            ) * 0.75 * mix(1.0, 0.7, light) + near * 0.3;

            color = mix(
                color,
                accent,
                clamp(glow * field.z, 0.0, 1.0)
            );

            float sheen = exp(-abs(q.x - q.y) * 18.0)
                * smoothstep(0.3, 0.8, v)
                * mix(0.1, 0.05, light);

            color = mix(
                color,
                ink,
                core * core * mix(0.4, 0.0, light) * field.z
                + sheen
            );

            color = mix(
                color,
                shade,
                smoothstep(0.35, 1.25, length(uv)) * 0.5
            );

            gl_FragColor = vec4(color, 1.0);
        }
    `;


    // Compile shader
    function compileShader(type, source) {
        const shader = gl.createShader(type);

        if (!shader) {
            return null;
        }

        gl.shaderSource(shader, source);
        gl.compileShader(shader);

        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            console.error(
                "Shader compilation error:",
                gl.getShaderInfoLog(shader)
            );

            gl.deleteShader(shader);
            return null;
        }

        return shader;
    }


    // Create WebGL program
    function createProgram() {
        const vertexShader = compileShader(
            gl.VERTEX_SHADER,
            vertexShaderSource
        );

        const fragmentShader = compileShader(
            gl.FRAGMENT_SHADER,
            fragmentShaderSource
        );

        if (!vertexShader || !fragmentShader) {
            gl.deleteShader(vertexShader);
            gl.deleteShader(fragmentShader);
            return null;
        }

        const program = gl.createProgram();

        if (!program) {
            gl.deleteShader(vertexShader);
            gl.deleteShader(fragmentShader);
            return null;
        }

        gl.attachShader(program, vertexShader);
        gl.attachShader(program, fragmentShader);

        gl.bindAttribLocation(program, 0, "position");
        gl.linkProgram(program);

        gl.deleteShader(vertexShader);
        gl.deleteShader(fragmentShader);

        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            console.error(
                "Program linking error:",
                gl.getProgramInfoLog(program)
            );

            gl.deleteProgram(program);
            return null;
        }

        return program;
    }


    let program = null;
    let buffer = null;
    let uniforms = {};
    let animationFrame = 0;
    let animationTime = 80;
    let lastTime = 0;

    let pointer = {
        x: 0,
        y: 0,
        active: false,
        pull: 0
    };

    let visible = true;
    let contextAvailable = true;

    const reducedMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    );


    // Build the WebGL scene
    function initializeShader() {
        program = createProgram();

        if (!program) {
            canvas.style.display = "none";
            return false;
        }

        gl.useProgram(program);

        const vertices = new Float32Array([
            -1, -1,
             3, -1,
            -1,  3
        ]);

        buffer = gl.createBuffer();

        if (!buffer) {
            gl.deleteProgram(program);
            program = null;
            canvas.style.display = "none";
            return false;
        }

        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(
            gl.ARRAY_BUFFER,
            vertices,
            gl.STATIC_DRAW
        );

        gl.enableVertexAttribArray(0);

        gl.vertexAttribPointer(
            0,
            2,
            gl.FLOAT,
            false,
            0,
            0
        );

        uniforms = {
            view: gl.getUniformLocation(program, "view"),
            field: gl.getUniformLocation(program, "field"),
            base: gl.getUniformLocation(program, "base"),
            accent: gl.getUniformLocation(program, "accent"),
            ink: gl.getUniformLocation(program, "ink")
        };

        gl.uniform3fv(uniforms.base, baseColor);
        gl.uniform3fv(uniforms.accent, accentColor);
        gl.uniform3fv(uniforms.ink, inkColor);

        canvas.style.display = "block";

        return true;
    }


    // Resize canvas while limiting pixel usage
    function resizeCanvas() {
        const rect = canvas.getBoundingClientRect();

        const ratio = Math.min(
            window.devicePixelRatio || 1,
            2
        );

        const area = Math.max(
            1,
            rect.width * rect.height * ratio * ratio
        );

        const fit = ratio * Math.min(
            1,
            Math.sqrt(2000000 / area)
        );

        const width = Math.max(
            1,
            Math.floor(rect.width * fit)
        );

        const height = Math.max(
            1,
            Math.floor(rect.height * fit)
        );

        if (
            canvas.width !== width ||
            canvas.height !== height
        ) {
            canvas.width = width;
            canvas.height = height;
        }

        if (program && contextAvailable) {
            gl.viewport(0, 0, width, height);
        }
    }


    // Mouse interaction
    function handlePointerMove(event) {
        const rect = canvas.getBoundingClientRect();

        const side = Math.max(
            1,
            Math.min(rect.width, rect.height)
        );

        pointer.x = (
            event.clientX - rect.left - rect.width / 2
        ) / side;

        pointer.y = (
            rect.height / 2 - (event.clientY - rect.top)
        ) / side;

        pointer.active = true;
    }

    function handlePointerLeave() {
        pointer.active = false;
    }

    hero.addEventListener("pointermove", handlePointerMove, listenerOptions);

    hero.addEventListener("pointerleave", handlePointerLeave, listenerOptions);


    // Draw each frame
    function draw(now) {
        animationFrame = 0;
        if (!program || !contextAvailable) {
            return;
        }

        const isRunning =
            visible &&
            !document.hidden &&
            !reducedMotion.matches;

        if (!isRunning) {
            lastTime = 0;
            return;
        }

        const delta = lastTime
            ? Math.min((now - lastTime) / 1000, 0.1)
            : 0;

        lastTime = now;

        const goal =
            pointer.active && settings.interactive ? 1 : 0;

        const ease = 1 - Math.exp(-delta * 3);

        pointer.pull += (goal - pointer.pull) * ease;

        animationTime += delta * settings.speed;

        gl.useProgram(program);

        gl.viewport(
            0,
            0,
            canvas.width,
            canvas.height
        );

        gl.uniform4f(
            uniforms.view,
            canvas.width,
            canvas.height,
            pointer.x,
            pointer.y
        );

        gl.uniform4f(
            uniforms.field,
            animationTime,
            settings.scale,
            settings.intensity,
            pointer.pull
        );

        gl.drawArrays(
            gl.TRIANGLES,
            0,
            3
        );

        animationFrame = requestAnimationFrame(draw);
    }


    // Start animation
    function startAnimation() {
        if (
            !animationFrame &&
            program &&
            contextAvailable &&
            visible &&
            !document.hidden &&
            !reducedMotion.matches
        ) {
            animationFrame = requestAnimationFrame(draw);
        }
    }


    // Stop animation
    function stopAnimation() {
        if (animationFrame) {
            cancelAnimationFrame(animationFrame);
            animationFrame = 0;
        }

        lastTime = 0;
    }


    // Detect whether the hero is visible
    const visibilityObserver = new IntersectionObserver(
        (entries) => {
            visible = entries[0].isIntersecting;

            if (visible) {
                startAnimation();
            } else {
                stopAnimation();
            }
        },
        { threshold: 0.01 }
    );

    visibilityObserver.observe(canvas);


    // Resize observer
    const resizeObserver = new ResizeObserver(() => {
        resizeCanvas();
        startAnimation();
    });

    resizeObserver.observe(canvas);

    

    // Pause when browser tab is hidden
    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            stopAnimation();
        } else {
            startAnimation();
        }
    }, listenerOptions);


    // Reduced motion preference
    reducedMotion.addEventListener("change", () => {
        if (reducedMotion.matches) {
            canvas.hidden = true;
            stopAnimation();
        } else {
            canvas.hidden = false;
            resizeCanvas();
            startAnimation();
        }
    }, listenerOptions);


    // WebGL context loss and restoration
    canvas.addEventListener("webglcontextlost", (event) => {
        event.preventDefault();

        contextAvailable = false;
        stopAnimation();
        program = null;
        buffer = null;
    }, listenerOptions);

    canvas.addEventListener("webglcontextrestored", () => {
        contextAvailable = true;

        if (initializeShader()) {
            resizeCanvas();
            startAnimation();
        }
    }, listenerOptions);


    // Initialize
    canvas.hidden = reducedMotion.matches;
    if (initializeShader()) {
        resizeCanvas();
        startAnimation();
    }

    return () => {
        stopAnimation();
        controller.abort();
        visibilityObserver.disconnect();
        resizeObserver.disconnect();
        gl.deleteBuffer(buffer);
        gl.deleteProgram(program);
    };
}
