import moderngl
import numpy as np
import glm
from vrm_loader import get_accessor_data, get_image_data
import config

MAX_JOINTS = config.MAX_JOINTS


class VRMRenderer:
    def __init__(self, ctx, vrm, buffer_data, primitives):
        self.ctx = ctx
        self.vrm = vrm
        self.buffer_data = buffer_data
        self.primitives = primitives

        self.prog = self.ctx.program(
            vertex_shader=f"""
                #version 330
                #define MAX_JOINTS {MAX_JOINTS}
                in vec3 in_position;
                in vec2 in_uv;
                in vec3 in_normal;
                in uvec4 in_joints;
                in vec4 in_weights;
                in vec4 in_color;
                uniform mat4 mvp;
                uniform mat4 model;
                uniform mat4 u_joint_matrices[MAX_JOINTS];
                uniform int u_use_skinning;
                uniform vec2 u_main_tex_scale;
                uniform vec2 u_main_tex_offset;
                out vec2 v_uv;
                out vec3 v_normal;
                out vec3 v_world_pos;
                out vec4 v_color;
                void main() {{
                    vec4 pos = vec4(in_position, 1.0);
                    vec3 nrm = in_normal;
                    if (u_use_skinning == 1) {{
                        mat4 skin_mat =
                            in_weights.x * u_joint_matrices[in_joints.x] +
                            in_weights.y * u_joint_matrices[in_joints.y] +
                            in_weights.z * u_joint_matrices[in_joints.z] +
                            in_weights.w * u_joint_matrices[in_joints.w];
                        pos = skin_mat * pos;
                        nrm = mat3(skin_mat) * nrm;
                    }}
                    gl_Position = mvp * pos;
                    // Apply texture ST parameters (scale and offset)
                    v_uv = in_uv * u_main_tex_scale + u_main_tex_offset;
                    v_normal = mat3(transpose(inverse(model))) * nrm;
                    v_world_pos = (model * pos).xyz;
                    v_color = in_color;
                }}
            """,
            fragment_shader="""
                #version 330
                in vec2 v_uv;
                in vec3 v_normal;
                in vec3 v_world_pos;
                in vec4 v_color;
                uniform sampler2D main_tex;
                uniform sampler2D shade_tex;
                uniform sampler2D emission_tex;
                uniform sampler2D sphere_tex;
                uniform sampler2D bump_tex;
                uniform int alpha_mode;
                uniform float alpha_cutoff;
                uniform vec3 color;
                uniform vec3 shade_color;
                uniform vec3 emission_color;
                uniform float shade_shift;
                uniform float shade_toony;
                uniform float indirect_intensity;
                uniform float bump_scale;
                uniform vec3 rim_color;
                uniform float rim_lighting_mix;
                uniform float rim_fresnel_power;
                uniform int has_bump_tex;
                uniform int has_rim;
                uniform int has_vertex_color;
                uniform vec3 shadow_color;
                uniform float receive_shadow_rate;
                uniform vec2 u_bump_tex_scale;
                uniform vec2 u_bump_tex_offset;
                out vec4 fragColor;
                
                vec3 apply_normal_map(vec3 norm, vec3 bump_sample) {
                    vec3 bump_normal = bump_sample * 2.0 - 1.0;
                    bump_normal.z = sqrt(max(0.0, 1.0 - dot(bump_normal.xy, bump_normal.xy)));
                    return normalize(norm + bump_normal * bump_scale);
                }
                
                void main() {
                    vec4 main_c = texture(main_tex, v_uv);
                    
                    if (alpha_mode == 1) {
                        if (main_c.a < alpha_cutoff) discard;
                    }
                    
                    // Apply vertex color modulation if available
                    if (has_vertex_color == 1) {
                        main_c *= v_color;
                    }
                    
                    vec3 shade_c = texture(shade_tex, v_uv).rgb;
                    vec3 emission_c = texture(emission_tex, v_uv).rgb;
                    vec3 sphere_c = texture(sphere_tex, v_uv).rgb;

                    vec3 light_dir = normalize(vec3(0.0, 1.0, 1.0));
                    vec3 norm = normalize(v_normal);
                    
                    // Apply normal mapping with ST parameters if available
                    if (has_bump_tex == 1) {
                        vec2 bump_uv = v_uv * u_bump_tex_scale + u_bump_tex_offset;
                        vec3 bump_sample = texture(bump_tex, bump_uv).rgb;
                        norm = apply_normal_map(norm, bump_sample);
                    }
                    
                    float dotNL = dot(norm, light_dir);
                    float lightIntensity = dotNL * 0.5 + 0.5;
                    lightIntensity = lightIntensity * 2.0 - 1.0;

                    float maxIntensityThreshold = mix(1.0, shade_shift, shade_toony);
                    float minIntensityThreshold = shade_shift;
                    float denom = max(0.0001, maxIntensityThreshold - minIntensityThreshold);
                    lightIntensity = clamp((lightIntensity - minIntensityThreshold) / denom, 0.0, 1.0);

                    // Enhanced shadow/shade with shadow_color and receive_shadow_rate
                    vec3 lit = color * main_c.rgb;
                    vec3 shade_color_enhanced = mix(shadow_color, shade_color, receive_shadow_rate);
                    vec3 shade = shade_color_enhanced * shade_c;
                    vec3 final_color = mix(shade, lit, lightIntensity);
                    
                    final_color += indirect_intensity * lit * 0.25;
                    final_color = min(final_color, lit);
                    final_color += emission_color * emission_c;
                    
                    // Enhanced sphere mapping
                    final_color += sphere_c * 0.5;
                    
                    // Rim lighting
                    if (has_rim == 1) {
                        vec3 view_dir = normalize(-v_world_pos);
                        float rim_dot = dot(norm, view_dir);
                        float rim = pow(max(0.0, 1.0 - rim_dot), rim_fresnel_power);
                        final_color += rim_color * rim * rim_lighting_mix * lit;
                    }

                    fragColor = vec4(final_color, main_c.a);
                }
            """,
        )

        # load semua texture ke GPU
        self.textures = {}
        all_img_indices = set()
        for prim in primitives:
            if prim["img_idx"] is not None:
                all_img_indices.add(prim["img_idx"])
            if prim["shade_img_idx"] is not None:
                all_img_indices.add(prim["shade_img_idx"])
            if prim.get("emission_img_idx") is not None:
                all_img_indices.add(prim["emission_img_idx"])
            if prim.get("sphere_img_idx") is not None:
                all_img_indices.add(prim["sphere_img_idx"])
            if prim.get("bump_img_idx") is not None:
                all_img_indices.add(prim["bump_img_idx"])

        for img_idx in all_img_indices:
            data, w, h = get_image_data(vrm, img_idx, buffer_data)
            tex = self.ctx.texture((w, h), 4, data)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.build_mipmaps()
            self.textures[img_idx] = tex

        self.default_texture = self.ctx.texture((1, 1), 4, b"\x00\x00\x00\xff")
        self.default_texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        
        # Default normal map (neutral blue)
        self.default_normal = self.ctx.texture((1, 1), 4, b"\x80\x80\xff\xff")
        self.default_normal.filter = (moderngl.NEAREST, moderngl.NEAREST)

        self.draw_list = []
        self.eye_buffers = {}
        self.last_eye_weights = {}
        for prim in primitives:
            geometry = prim.get("eye_geometry")
            if geometry and geometry[2]:
                if geometry not in self.eye_buffers:
                    streams = []
                    for field in ("positions", "normals"):
                        base = prim[field]
                        buffer = self.ctx.buffer(base, dynamic=True)
                        deltas = []
                        for name, scale, pos_index, norm_index in geometry[2]:
                            index = pos_index if field == "positions" else norm_index
                            if index is not None:
                                delta = get_accessor_data(vrm, index, buffer_data)
                                deltas.append((name, delta * scale))
                        streams.append((buffer, base, deltas))
                    self.eye_buffers[geometry] = streams
                position_stream, normal_stream = self.eye_buffers[geometry]
                vbo, nbo = position_stream[0], normal_stream[0]
            else:
                vbo = self.ctx.buffer(prim["positions"])
                nbo = self.ctx.buffer(prim["normals"])
            uvbo = self.ctx.buffer(prim["uvs"].tobytes())
            ibo = self.ctx.buffer(prim["indices"].tobytes())

            n_verts = prim["positions"].shape[0]
            if prim["joints0"] is not None:
                jbo = self.ctx.buffer(prim["joints0"].astype(np.uint32).tobytes())
                wbo = self.ctx.buffer(prim["weights0"].astype(np.float32).tobytes())
            else:
                jbo = self.ctx.buffer(np.zeros((n_verts, 4), dtype=np.uint32).tobytes())
                wbo = self.ctx.buffer(np.zeros((n_verts, 4), dtype=np.float32).tobytes())
            
            # Vertex color buffer
            if prim.get("vertex_colors") is not None:
                cbo = self.ctx.buffer(prim["vertex_colors"].tobytes())
            else:
                cbo = self.ctx.buffer(np.ones((n_verts, 4), dtype=np.float32).tobytes())

            vao = self.ctx.vertex_array(
                self.prog,
                [
                    (vbo, "3f", "in_position"),
                    (uvbo, "2f", "in_uv"),
                    (nbo, "3f", "in_normal"),
                    (jbo, "4u", "in_joints"),
                    (wbo, "4f", "in_weights"),
                    (cbo, "4f", "in_color"),
                ],
                ibo,
            )
            self.draw_list.append({
                "vao": vao,
                "skin_idx": prim.get("skin_idx"),
                "main_tex": self.textures.get(prim["img_idx"], self.default_texture),
                "shade_tex": self.textures.get(prim["shade_img_idx"], self.default_texture),
                "emission_tex": self.textures.get(prim.get("emission_img_idx"), self.default_texture),
                "sphere_tex": self.textures.get(prim.get("sphere_img_idx"), self.default_texture),
                "bump_tex": self.textures.get(prim.get("bump_img_idx"), self.default_normal),
                "alpha_mode": prim["alpha_mode"],
                "alpha_cutoff": prim["alpha_cutoff"],
                "double_sided": prim["double_sided"],
                "shade_color": prim["shade_color"],
                "color": prim["color"],
                "emission_color": prim["emission_color"],
                "shade_shift": prim["shade_shift"],
                "shade_toony": prim["shade_toony"],
                "indirect_intensity": prim["indirect_intensity"],
                "bump_scale": prim.get("bump_scale", 1.0),
                "rim_color": prim.get("rim_color", [0.0, 0.0, 0.0]),
                "rim_lighting_mix": prim.get("rim_lighting_mix", 0.0),
                "rim_fresnel_power": prim.get("rim_fresnel_power", 5.0),
                "has_bump": 1 if prim.get("bump_img_idx") is not None else 0,
                "has_rim": 1 if prim.get("rim_lighting_mix", 0.0) > 0.0 else 0,
                "has_vertex_color": 1 if prim.get("vertex_colors") is not None else 0,
                # Shadow/Shade Enhancement
                "shadow_color": prim.get("shadow_color", [0.6, 0.6, 0.6]),
                "receive_shadow_rate": prim.get("receive_shadow_rate", 1.0),
                # Texture ST parameters
                "main_tex_scale": prim.get("main_tex_scale", [1.0, 1.0]),
                "main_tex_offset": prim.get("main_tex_offset", [0.0, 0.0]),
                "bump_tex_scale": prim.get("bump_tex_scale", [1.0, 1.0]),
                "bump_tex_offset": prim.get("bump_tex_offset", [0.0, 0.0]),
            })

    def _upload_joint_matrices(self, matrices):
        flat = np.array([list(m) for m in matrices], dtype=np.float32).flatten()
        self.prog["u_joint_matrices"].write(flat.tobytes())

    def _update_eyes(self, weights):
        if weights == self.last_eye_weights:
            return
        for streams in self.eye_buffers.values():
            for buffer, base, deltas in streams:
                if deltas:
                    morphed = base.copy()
                    for name, delta in deltas:
                        weight = weights.get(name, 0.0)
                        if weight:
                            morphed += weight * delta
                    buffer.write(morphed)
        self.last_eye_weights = weights.copy()

    def render(self, mvp, model, joint_matrices_by_skin=None, eye_weights=None):
        self._update_eyes(eye_weights or {})
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        # self.ctx.disable(moderngl.CULL_FACE)   # (dibiarkan sebagai komen)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        self.prog["mvp"].write(mvp)
        self.prog["model"].write(model)
        
        # Set texture unit assignments once
        self.prog["main_tex"].value = 0
        self.prog["shade_tex"].value = 1
        self.prog["emission_tex"].value = 2
        self.prog["sphere_tex"].value = 3
        self.prog["bump_tex"].value = 4

        uploaded_skin = None
        last_uniforms = {}

        def render_draw(draw):
            nonlocal uploaded_skin
            skin_idx = draw.get("skin_idx")
            use_skinning = 0
            if skin_idx is not None and joint_matrices_by_skin and skin_idx in joint_matrices_by_skin:
                if uploaded_skin != skin_idx:
                    self._upload_joint_matrices(joint_matrices_by_skin[skin_idx])
                    uploaded_skin = skin_idx
                use_skinning = 1
            
            if last_uniforms.get("u_use_skinning") != use_skinning:
                self.prog["u_use_skinning"].value = use_skinning
                last_uniforms["u_use_skinning"] = use_skinning

            draw["main_tex"].use(location=0)
            draw["shade_tex"].use(location=1)
            draw["emission_tex"].use(location=2)
            draw["sphere_tex"].use(location=3)
            draw["bump_tex"].use(location=4)
            
            # Only update uniforms if they changed
            if last_uniforms.get("alpha_cutoff") != draw["alpha_cutoff"]:
                self.prog["alpha_cutoff"].value = draw["alpha_cutoff"]
                last_uniforms["alpha_cutoff"] = draw["alpha_cutoff"]
            
            color_tuple = tuple(draw["color"])
            if last_uniforms.get("color") != color_tuple:
                self.prog["color"].value = color_tuple
                last_uniforms["color"] = color_tuple
            
            shade_color_tuple = tuple(draw["shade_color"])
            if last_uniforms.get("shade_color") != shade_color_tuple:
                self.prog["shade_color"].value = shade_color_tuple
                last_uniforms["shade_color"] = shade_color_tuple
            
            emission_color_tuple = tuple(draw["emission_color"])
            if last_uniforms.get("emission_color") != emission_color_tuple:
                self.prog["emission_color"].value = emission_color_tuple
                last_uniforms["emission_color"] = emission_color_tuple
            
            if last_uniforms.get("shade_shift") != draw["shade_shift"]:
                self.prog["shade_shift"].value = draw["shade_shift"]
                last_uniforms["shade_shift"] = draw["shade_shift"]
            
            if last_uniforms.get("shade_toony") != draw["shade_toony"]:
                self.prog["shade_toony"].value = draw["shade_toony"]
                last_uniforms["shade_toony"] = draw["shade_toony"]
            
            if last_uniforms.get("indirect_intensity") != draw["indirect_intensity"]:
                self.prog["indirect_intensity"].value = draw["indirect_intensity"]
                last_uniforms["indirect_intensity"] = draw["indirect_intensity"]
            
            # Normal mapping uniforms
            if last_uniforms.get("bump_scale") != draw["bump_scale"]:
                self.prog["bump_scale"].value = draw["bump_scale"]
                last_uniforms["bump_scale"] = draw["bump_scale"]
            
            if last_uniforms.get("has_bump_tex") != draw["has_bump"]:
                self.prog["has_bump_tex"].value = draw["has_bump"]
                last_uniforms["has_bump_tex"] = draw["has_bump"]
            
            # Rim lighting uniforms
            rim_color_tuple = tuple(draw["rim_color"])
            if last_uniforms.get("rim_color") != rim_color_tuple:
                self.prog["rim_color"].value = rim_color_tuple
                last_uniforms["rim_color"] = rim_color_tuple
            
            if last_uniforms.get("rim_lighting_mix") != draw["rim_lighting_mix"]:
                self.prog["rim_lighting_mix"].value = draw["rim_lighting_mix"]
                last_uniforms["rim_lighting_mix"] = draw["rim_lighting_mix"]
            
            if last_uniforms.get("rim_fresnel_power") != draw["rim_fresnel_power"]:
                self.prog["rim_fresnel_power"].value = draw["rim_fresnel_power"]
                last_uniforms["rim_fresnel_power"] = draw["rim_fresnel_power"]
            
            if last_uniforms.get("has_rim") != draw["has_rim"]:
                self.prog["has_rim"].value = draw["has_rim"]
                last_uniforms["has_rim"] = draw["has_rim"]
            
            # Vertex color uniforms
            if last_uniforms.get("has_vertex_color") != draw["has_vertex_color"]:
               self.prog["has_vertex_color"].value = draw["has_vertex_color"]
               last_uniforms["has_vertex_color"] = draw["has_vertex_color"]
            
            # Shadow/Shade Enhancement uniforms
            shadow_color_tuple = tuple(draw["shadow_color"])
            if last_uniforms.get("shadow_color") != shadow_color_tuple:
               self.prog["shadow_color"].value = shadow_color_tuple
               last_uniforms["shadow_color"] = shadow_color_tuple
            
            if last_uniforms.get("receive_shadow_rate") != draw["receive_shadow_rate"]:
               self.prog["receive_shadow_rate"].value = draw["receive_shadow_rate"]
               last_uniforms["receive_shadow_rate"] = draw["receive_shadow_rate"]
            
            # Texture ST parameters
            main_tex_scale_tuple = tuple(draw["main_tex_scale"])
            if last_uniforms.get("u_main_tex_scale") != main_tex_scale_tuple:
               self.prog["u_main_tex_scale"].value = main_tex_scale_tuple
               last_uniforms["u_main_tex_scale"] = main_tex_scale_tuple
            
            main_tex_offset_tuple = tuple(draw["main_tex_offset"])
            if last_uniforms.get("u_main_tex_offset") != main_tex_offset_tuple:
               self.prog["u_main_tex_offset"].value = main_tex_offset_tuple
               last_uniforms["u_main_tex_offset"] = main_tex_offset_tuple
            
            bump_tex_scale_tuple = tuple(draw["bump_tex_scale"])
            if last_uniforms.get("u_bump_tex_scale") != bump_tex_scale_tuple:
               self.prog["u_bump_tex_scale"].value = bump_tex_scale_tuple
               last_uniforms["u_bump_tex_scale"] = bump_tex_scale_tuple
            
            bump_tex_offset_tuple = tuple(draw["bump_tex_offset"])
            if last_uniforms.get("u_bump_tex_offset") != bump_tex_offset_tuple:
               self.prog["u_bump_tex_offset"].value = bump_tex_offset_tuple
               last_uniforms["u_bump_tex_offset"] = bump_tex_offset_tuple
            
            draw["vao"].render(moderngl.TRIANGLES)

        # Pass 1: OPAQUE
        self.ctx.depth_mask = True
        self.prog["alpha_mode"].value = 0
        for draw in self.draw_list:
            if draw["alpha_mode"] == "OPAQUE":
                render_draw(draw)

        # Pass 2: MASK
        self.prog["alpha_mode"].value = 1
        for draw in self.draw_list:
            if draw["alpha_mode"] == "MASK":
                render_draw(draw)

        # Pass 3: BLEND
        self.ctx.depth_mask = False
        self.prog["alpha_mode"].value = 0
        for draw in self.draw_list:
            if draw["alpha_mode"] == "BLEND":
                render_draw(draw)
        
        self.ctx.depth_mask = True
