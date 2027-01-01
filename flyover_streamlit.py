"""KML drone flyover generator for Google Earth Pro.
Run: pip install -r requirements.txt && streamlit run flyover_streamlit.py
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import streamlit as st

KML_NS = "http://www.opengis.net/kml/2.2"
GX_NS = "http://www.google.com/kml/ext/2.2"
ET.register_namespace("", KML_NS)
ET.register_namespace("gx", GX_NS)


def parse_kml(data: bytes):
    root = ET.fromstring(data)
    tracks = []
    for line in root.findall(".//{*}LineString"):
        coords = line.find("{*}coordinates")
        if coords is None or not coords.text:
            continue
        rows = []
        for token in coords.text.split():
            fields = token.split(",")
            if len(fields) < 2:
                continue
            try:
                lon, lat = float(fields[0]), float(fields[1])
                alt = float(fields[2]) if len(fields) >= 3 and fields[2] else np.nan
                if all(map(math.isfinite, (lon, lat))) and -180 <= lon <= 180 and -90 <= lat <= 90:
                    rows.append((lon, lat, alt if math.isfinite(alt) else np.nan))
            except ValueError:
                continue
        if len(rows) >= 2:
            tracks.append(np.array(rows, dtype=float))
    if not tracks:
        raise ValueError("No valid LineString containing at least two coordinates was found in the KML.")
    return tracks


def cumulative_distance(coords):
    # Haversine formula, including routes crossing the antimeridian.
    lon = np.radians(coords[:, 0]); lat = np.radians(coords[:, 1])
    dlon = np.diff(lon); dlat = np.diff(lat)
    a = np.sin(dlat / 2)**2 + np.cos(lat[:-1])*np.cos(lat[1:])*np.sin(dlon / 2)**2
    step = 2 * 6371000.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return np.r_[0, np.cumsum(step)]


def moving_average(a, radius):
    if radius <= 0:
        return a.copy()
    width = radius * 2 + 1
    padded = np.pad(a, (radius, radius), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def build_track(track, spacing, smooth_m, max_jump_m):
    dist = cumulative_distance(track)
    jumps = np.diff(dist)
    if np.any(jumps > max_jump_m):
        raise ValueError(f"The route contains a GPS jump of {jumps.max():.0f} m. Increase the threshold or use a continuous route.")
    keep = np.r_[True, np.diff(dist) > 0.05]
    track, dist = track[keep], dist[keep]
    if len(track) < 2 or dist[-1] < 2:
        raise ValueError("The route is too short or contains only coincident points.")
    n = max(2, int(np.ceil(dist[-1] / spacing)) + 1)
    if n > 20000:
        raise ValueError("Too many KML camera positions (>20,000). Increase the sampling interval.")
    s = np.linspace(0, dist[-1], n)
    # Unwrap longitude across the antimeridian.
    lon = np.degrees(np.unwrap(np.radians(track[:, 0])))
    lat = np.interp(s, dist, track[:, 1])
    lon = np.interp(s, dist, lon)
    alt_available = np.isfinite(track[:, 2]).sum() >= 2
    if alt_available:
        valid = np.isfinite(track[:, 2])
        alt = np.interp(s, dist[valid], track[valid, 2])
    else:
        alt = np.zeros(n)
    # Spatial smoothing of the horizontal route and elevation profile.
    radius = int(round(smooth_m / max(s[1] - s[0], 0.1) / 2))
    lon = moving_average(lon, radius)
    lat = moving_average(lat, radius)
    if alt_available:
        alt = moving_average(alt, radius)
    return s, lon, lat, alt, alt_available, dist[-1]


def bearing(lon1, lat1, lon2, lat2):
    a, b = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(b)
    y = np.cos(a)*np.sin(b) - np.sin(a)*np.cos(b)*np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def tag(parent, name, text=None, ns=KML_NS, **attrib):
    child = ET.SubElement(parent, f"{{{ns}}}{name}", attrib)
    if text is not None:
        child.text = str(text)
    return child


def generate_kml(track, name, speed_kmh, height_m, tilt_deg, lookahead_m,
                 spacing_m, smooth_m, max_jump_m, altitude_offset_m,
                 show_path, altitude_mode):
    s, lon, lat, alt, has_alt, total = build_track(track, spacing_m, smooth_m, max_jump_m)
    if altitude_mode == "absolute" and not has_alt:
        raise ValueError("This KML has no usable elevations. Select terrain-relative altitude or upload a KML with elevations.")
    # Aim towards a future route point; use a backward window at the end.
    forward = max(1, int(round(lookahead_m / max(s[1] - s[0], 0.1))))
    headings = []
    for i in range(len(s)):
        j = min(len(s) - 1, i + forward)
        k = i if j > i else max(0, i - forward)
        headings.append(float(bearing(lon[k], lat[k], lon[j], lat[j])))
    # relativeToGround uses the Google Earth terrain as its reference.
    camera_alt = alt + height_m + altitude_offset_m if altitude_mode == "absolute" else np.full(len(s), height_m)
    root = ET.Element(f"{{{KML_NS}}}kml")
    doc = tag(root, "Document")
    tag(doc, "name", f"Flyover - {name}")
    if show_path:
        style = tag(doc, "Style", id="routeStyle")
        ls = tag(style, "LineStyle")
        tag(ls, "color", "ff00ffff")
        tag(ls, "width", "3")
        pm = tag(doc, "Placemark")
        tag(pm, "name", "Original route")
        tag(pm, "styleUrl", "#routeStyle")
        line = tag(pm, "LineString")
        tag(line, "tessellate", "1")
        tag(line, "altitudeMode", "clampToGround")
        tag(line, "coordinates", " ".join(f"{x:.8f},{y:.8f}" for x, y in track[:, :2]))
    tour = tag(doc, "Tour", ns=GX_NS)
    tag(tour, "name", "Play flyover")
    playlist = tag(tour, "Playlist", ns=GX_NS)
    speed_ms = speed_kmh / 3.6
    durations = np.diff(s) / speed_ms
    for i in range(len(s)):
        fly = tag(playlist, "FlyTo", ns=GX_NS)
        # First FlyTo initializes the camera; subsequent steps advance at constant nominal speed.
        duration = 0.1 if i == 0 else float(durations[i-1])
        tag(fly, "duration", f"{duration:.4f}", ns=GX_NS)
        tag(fly, "flyToMode", "smooth", ns=GX_NS)
        camera = tag(fly, "Camera")
        tag(camera, "longitude", f"{((lon[i]+180)%360)-180:.9f}")
        tag(camera, "latitude", f"{lat[i]:.9f}")
        tag(camera, "altitude", f"{camera_alt[i]:.3f}")
        tag(camera, "heading", f"{headings[i]:.3f}")
        tag(camera, "tilt", f"{tilt_deg:.2f}")
        tag(camera, "roll", "0")
        tag(camera, "altitudeMode", altitude_mode)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), total, len(s), has_alt


st.set_page_config(page_title="KML Drone Flyover", page_icon="🛩️", layout="centered")
st.title("Drone Flyover for Google Earth Pro")
st.write("Upload a KML route, adjust the flight and camera settings, and download a playable Google Earth Pro tour.")

upload = st.file_uploader(
    "Route file (KML)", type=["kml", "txt"],
    help="Upload a KML file containing a LineString route (longitude, latitude, optional elevation). TXT files containing KML XML are also accepted. If several routes exist, the first is used.",
)
with st.form("options"):
    c1, c2 = st.columns(2)
    with c1:
        speed = st.number_input(
            "Flight speed (km/h)", 1.0, 300.0, 100.0, 1.0,
            help="Nominal speed along the route. Higher values shorten the tour; actual playback smoothness depends on Google Earth Pro.",
        )
        height = st.number_input(
            "Flight height (m)", 5.0, 2000.0, 40.0, 5.0,
            help="Camera height above the reference surface: above GPS elevation in absolute mode, or above Google Earth terrain in terrain-relative mode.",
        )
        tilt = st.slider(
            "Tilt from vertical (°)", 0, 90, 80,
            help="Camera viewing angle measured from straight down: 0° looks vertically at the ground, 90° looks toward the horizon. 80° gives a forward-looking drone view.",
        )
        lookahead = st.slider(
            "Heading look-ahead (m)", 5, 150, 30, 5,
            help="Distance ahead along the route used to calculate camera heading. Larger values anticipate turns more gently; smaller values follow bends more closely.",
        )
    with c2:
        spacing = st.number_input(
            "Camera sampling interval (m)", 2.0, 100.0, 15.0, 1.0,
            help="Approximate distance between successive camera positions. Smaller intervals follow the route more closely but create larger KML files and more tour steps.",
        )
        smooth = st.slider(
            "Route smoothing window (m)", 0, 100, 20, 5,
            help="Spatial moving-average window applied to the route and available elevations. Larger values reduce GPS jitter but can cut corners; 0 disables smoothing.",
        )
        max_jump = st.number_input(
            "Maximum GPS jump (m)", 50.0, 50000.0, 1000.0, 50.0,
            help="Maximum allowed distance between two consecutive original GPS points. Larger gaps cause generation to stop so the drone does not fly across missing route sections.",
        )
        offset = st.number_input(
            "GPS elevation correction (m)", -500.0, 500.0, 0.0, 5.0,
            help="Vertical correction added to the GPS elevations in absolute-altitude mode only. Use it to compensate for elevation-datum differences; ignored in terrain-relative mode.",
        )
    mode_label = st.radio(
        "Camera altitude reference",
        ["GPS elevation + flight height (absolute)", "Height above terrain (relativeToGround)"],
        help="Absolute mode uses the route's GPS elevations plus flight height and correction. Terrain-relative mode uses Google Earth's terrain elevation and ignores GPS elevations and their correction.",
    )
    show_path = st.checkbox(
        "Show route on terrain", value=True,
        help="Include the original route as a visible line on the ground in the exported KML. Uncheck to export the camera tour without a route overlay.",
    )
    submitted = st.form_submit_button("Generate flyover", type="primary")

if upload is not None:
    try:
        tracks = parse_kml(upload.getvalue())
        st.caption(f"LineString routes found: {len(tracks)}. Using the first route ({len(tracks[0])} points).")
    except (ET.ParseError, ValueError) as exc:
        st.error(f"Cannot read file: {exc}")
        tracks = []
else:
    tracks = []

if submitted:
    st.session_state.pop("flyover_result", None)
    if not tracks:
        st.error("Please upload a valid KML route first.")
    else:
        try:
            mode = "absolute" if mode_label.startswith("GPS elevation") else "relativeToGround"
            result, length, n, has_alt = generate_kml(
                tracks[0], Path(upload.name).stem, speed, height, tilt,
                lookahead, spacing, smooth, max_jump, offset, show_path, mode,
            )
            st.success(f"Tour generated: {length/1000:.2f} km, {n} camera positions, nominal duration {length/(speed/3.6)/60:.1f} minutes.")
            if not has_alt:
                st.warning("The route has no usable elevations. Use terrain-relative altitude.")
            if mode == "absolute":
                st.info("GPS elevations are interpreted as absolute elevations. If their vertical datum differs from Google Earth's terrain, the camera may be too high or pass through terrain. Adjust the GPS elevation correction if needed.")
            else:
                st.info("Terrain-relative altitude uses Google Earth's terrain elevation. Actual visual clearance depends on the terrain model and client behavior.")
            st.session_state["flyover_result"] = (result, f"{Path(upload.name).stem}_flyover.kml", upload.name)
        except Exception as exc:
            st.error(f"Unable to generate tour: {exc}")

if upload is not None and "flyover_result" in st.session_state:
    data, filename, source_name = st.session_state["flyover_result"]
    if source_name == upload.name:
        st.download_button(
            "Download flyover KML", data=data, file_name=filename,
            mime="application/vnd.google-earth.kml+xml", on_click="ignore",
        )

st.markdown("**Usage:** Open the downloaded KML in **Google Earth Pro (desktop)**, select **Play flyover**, and press Play.")
st.caption("This generates a gx:Tour KML, not a video. Tour timing is nominal; playback depends on Google Earth Pro and computer performance.")
