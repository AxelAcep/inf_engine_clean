from collections import defaultdict
import io
import numpy as np
from pygltflib import GLTF2
from PIL import Image

from eye_motion import EYE_CHANNELS


def get_accessor_data(vrm, accessor_idx, buffer_data):
    accessor = vrm.accessors[accessor_idx]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[accessor.type]
    dtypes = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    dtype = np.dtype(dtypes[accessor.componentType])

    def read(view_index, offset, count, columns, element_type):
        view = vrm.bufferViews[view_index]
        item_size = element_type.itemsize
        return np.ndarray((count, columns), dtype=element_type, buffer=buffer_data,
                          offset=(view.byteOffset or 0) + (offset or 0),
                          strides=(view.byteStride or columns * item_size, item_size))

    if accessor.bufferView is None:
        data = np.zeros((accessor.count, width), dtype=dtype)
    else:
        data = read(accessor.bufferView, accessor.byteOffset, accessor.count, width, dtype)
    sparse = accessor.sparse
    if sparse and sparse.count:
        indices, values = sparse.indices, sparse.values
        rows = read(indices.bufferView, indices.byteOffset, sparse.count, 1,
                    np.dtype(dtypes[indices.componentType])).ravel()
        data = data.copy()
        data[rows] = read(values.bufferView, values.byteOffset, sparse.count, width, dtype)
    return data


def normalize_weights(raw, dtype_str):
    if dtype_str == 'B':      # normalized ubyte
        return raw.astype(np.float32) / 255.0
    if dtype_str == 'H':      # normalized ushort
        return raw.astype(np.float32) / 65535.0
    return raw.astype(np.float32)  # sudah float


def get_image_data(vrm, image_idx, buffer_data):
    img = vrm.images[image_idx]
    bv = vrm.bufferViews[img.bufferView]
    start = bv.byteOffset
    raw = buffer_data[start:start + bv.byteLength]
    pil = Image.open(io.BytesIO(raw)).convert("RGBA")
    # pil = pil.transpose(Image.FLIP_TOP_BOTTOM)   # (dibiarkan sesuai asli)
    return pil.tobytes(), pil.width, pil.height


def get_mtoon_props(mtoon):
    floats = mtoon.get("floatProperties", {})
    vectors = mtoon.get("vectorProperties", {})
    textures = mtoon.get("textureProperties", {})
    return {
        "shade_color": vectors.get("_ShadeColor", [0.8, 0.8, 0.8, 1.0])[:3],
        "color": vectors.get("_Color", [1.0, 1.0, 1.0, 1.0])[:3],
        "emission_color": vectors.get("_EmissionColor", [0.0, 0.0, 0.0, 1.0])[:3],
        "shade_shift": floats.get("_ShadeShift", 0.0),
        "shade_toony": floats.get("_ShadeToony", 0.9),
        "indirect_intensity": floats.get("_IndirectLightIntensity", 0.1),
        # Shadow/Shade Enhancement
        "shadow_color": vectors.get("_ShadowColor", [0.6, 0.6, 0.6, 1.0])[:3],
        "receive_shadow_rate": floats.get("_ReceiveShadowRate", 1.0),
        # Normal mapping
        "bump_scale": floats.get("_BumpScale", 1.0),
        # Rim lighting
        "rim_color": vectors.get("_RimColor", [0.0, 0.0, 0.0, 1.0])[:3],
        "rim_lighting_mix": floats.get("_RimLightingMix", 0.0),
        "rim_fresnel_power": floats.get("_RimFresnelPower", 5.0),
        # Sphere mapping
        "sphere_add_uv_mode": floats.get("_SphereAddUVLocalMode", 0.0),
        # Texture ST parameters (scale/offset)
        "main_tex_scale": vectors.get("_MainTex_ST", [1.0, 1.0, 0.0, 0.0])[:2],
        "main_tex_offset": vectors.get("_MainTex_ST", [1.0, 1.0, 0.0, 0.0])[2:4],
        "bump_tex_scale": vectors.get("_BumpMap_ST", [1.0, 1.0, 0.0, 0.0])[:2],
        "bump_tex_offset": vectors.get("_BumpMap_ST", [1.0, 1.0, 0.0, 0.0])[2:4],
        # Textures
        "shade_tex_idx": textures.get("_ShadeTexture"),
        "main_tex_idx": textures.get("_MainTex"),
        "emission_tex_idx": textures.get("_EmissionMap"),
        "sphere_tex_idx": textures.get("_SphereAdd"),
        "bump_tex_idx": textures.get("_BumpMap"),
    }


def load_vrm(filepath):
    vrm = GLTF2.load_binary(filepath)
    buffer_data = vrm.binary_blob()
    vrm_ext = vrm.extensions.get("VRM", {})
    mtoon_materials = vrm_ext.get("materialProperties", [])

    # node -> skin index, dipakai buat nandain primitive mana yang perlu di-skin
    mesh_skin_map = {}
    for node in vrm.nodes:
        if node.mesh is not None:
            mesh_skin_map[node.mesh] = node.skin  # bisa None kalau node itu gak di-skin

    eye_binds = defaultdict(list)
    for group in vrm_ext.get("blendShapeMaster", {}).get("blendShapeGroups", []):
        name = group.get("name")
        if name in EYE_CHANNELS:
            for bind in group.get("binds", []):
                eye_binds[bind["mesh"]].append((name, bind["index"], bind["weight"] / 100.0))

    primitives = []
    for mesh_idx, mesh in enumerate(vrm.meshes):
        for prim in mesh.primitives:
            # Use views directly without unnecessary astype() when possible
            positions = get_accessor_data(vrm, prim.attributes.POSITION, buffer_data).astype(np.float32)
            uvs = get_accessor_data(vrm, prim.attributes.TEXCOORD_0, buffer_data).astype(np.float32)
            normals = get_accessor_data(vrm, prim.attributes.NORMAL, buffer_data).astype(np.float32)
            indices = get_accessor_data(vrm, prim.indices, buffer_data).flatten().astype(np.uint32)

            # --- skinning attributes (buat posing) ---
            joints0 = None
            weights0 = None
            if prim.attributes.JOINTS_0 is not None:
                joints0 = get_accessor_data(vrm, prim.attributes.JOINTS_0, buffer_data).astype(np.uint32)
            if prim.attributes.WEIGHTS_0 is not None:
                w_accessor = vrm.accessors[prim.attributes.WEIGHTS_0]
                w_component_type = {5121: 'B', 5123: 'H', 5126: 'f'}
                w_fmt = w_component_type[w_accessor.componentType]
                raw_w = get_accessor_data(vrm, prim.attributes.WEIGHTS_0, buffer_data)
                weights0 = normalize_weights(raw_w, w_fmt)

            # --- vertex colors ---
            vertex_colors = None
            if prim.attributes.COLOR_0 is not None:
                color_data = get_accessor_data(vrm, prim.attributes.COLOR_0, buffer_data)
                # Normalize if necessary (typically stored as unsigned bytes)
                color_accessor = vrm.accessors[prim.attributes.COLOR_0]
                if color_accessor.componentType == 5121:  # unsigned byte
                    vertex_colors = color_data.astype(np.float32) / 255.0
                else:
                    vertex_colors = color_data.astype(np.float32)

            skin_idx = mesh_skin_map.get(mesh_idx)

            mat = vrm.materials[prim.material] if prim.material is not None else None
            alpha_mode = mat.alphaMode if mat else "OPAQUE"
            alpha_cutoff = mat.alphaCutoff if mat is not None and mat.alphaCutoff is not None else 0.5
            double_sided = mat.doubleSided if mat is not None else False

            mtoon = mtoon_materials[prim.material] if prim.material is not None and prim.material < len(mtoon_materials) else {}
            props = get_mtoon_props(mtoon)

            # Ambil main texture dari MToon _MainTex, BUKAN dari PBR
            main_tex_idx = props.get("main_tex_idx")
            img_idx = vrm.textures[main_tex_idx].source if main_tex_idx is not None and main_tex_idx < len(vrm.textures) else None

            # resolve shade texture image index
            shade_tex_idx = props["shade_tex_idx"]
            shade_img_idx = vrm.textures[shade_tex_idx].source if shade_tex_idx is not None and shade_tex_idx < len(vrm.textures) else img_idx

            emission_tex_idx = props.get("emission_tex_idx")
            emission_img_idx = vrm.textures[emission_tex_idx].source if emission_tex_idx is not None and emission_tex_idx < len(vrm.textures) else None

            sphere_tex_idx = props.get("sphere_tex_idx")
            sphere_img_idx = vrm.textures[sphere_tex_idx].source if sphere_tex_idx is not None and sphere_tex_idx < len(vrm.textures) else None

            # resolve bump texture image index
            bump_tex_idx = props.get("bump_tex_idx")
            bump_img_idx = vrm.textures[bump_tex_idx].source if bump_tex_idx is not None and bump_tex_idx < len(vrm.textures) else None

            # Tiap material bisa memakai accessor wajah yang sama. Simpan indeks
            # agar renderer cukup memperbarui satu pasang vertex buffer bersama.
            eye_targets = []
            for name, index, weight in eye_binds[mesh_idx]:
                if 0 <= index < len(prim.targets or []):
                    target = prim.targets[index]
                    eye_targets.append((name, weight, target.get("POSITION"), target.get("NORMAL")))
            primitives.append({
                "eye_geometry": (prim.attributes.POSITION, prim.attributes.NORMAL, tuple(eye_targets)),
                "positions": positions,
                "uvs": uvs,
                "normals": normals,
                "indices": indices,
                "joints0": joints0,
                "weights0": weights0,
                "vertex_colors": vertex_colors,
                "skin_idx": skin_idx,
                "img_idx": img_idx,
                "shade_img_idx": shade_img_idx,
                "emission_img_idx": emission_img_idx,
                "sphere_img_idx": sphere_img_idx,
                "bump_img_idx": bump_img_idx,
                "alpha_mode": alpha_mode,
                "alpha_cutoff": alpha_cutoff,
                "double_sided": double_sided,
                "shade_color": props["shade_color"],
                "color": props["color"],
                "emission_color": props["emission_color"],
                "shade_shift": props["shade_shift"],
                "shade_toony": props["shade_toony"],
                "indirect_intensity": props["indirect_intensity"],
                "bump_scale": props["bump_scale"],
                "rim_color": props["rim_color"],
                "rim_lighting_mix": props["rim_lighting_mix"],
                "rim_fresnel_power": props["rim_fresnel_power"],
                # Shadow/Shade Enhancement
                "shadow_color": props["shadow_color"],
                "receive_shadow_rate": props["receive_shadow_rate"],
                # Texture ST parameters
                "main_tex_scale": props["main_tex_scale"],
                "main_tex_offset": props["main_tex_offset"],
                "bump_tex_scale": props["bump_tex_scale"],
                "bump_tex_offset": props["bump_tex_offset"],
            })

    print(f"Total primitives: {len(primitives)}")
    return vrm, buffer_data, primitives