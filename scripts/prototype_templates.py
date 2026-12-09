#!/usr/bin/env python3
"""Prototype new format templates and render against example data."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.formatting import _get_jinja_env

EXAMPLE = os.path.join(os.path.dirname(__file__), "../user_data/example")

def load(name):
    path = os.path.join(EXAMPLE, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

# ── New templates ──────────────────────────────────────────────────────

T_GENERAL_INFO = """### General Info
{% if data.synopsis %}
Synopsis: {{ data.synopsis }} <<<<<<<<<<{{ ' ' }}{{ path }}.synopsis
{% endif %}{% if data.main_objective %}
Main Objective: {{ data.main_objective }} <<<<<<<<<<{{ ' ' }}{{ path }}.main_objective
{% endif %}{% if data.setting %}
Setting: {{ data.setting }} <<<<<<<<<<{{ ' ' }}{{ path }}.setting
{% endif %}{% set _has_rule_text = false %}{% for _s, _r in (data.rules | default({})).items() %}{% if _r.text %}{% set _has_rule_text = true %}{% endif %}{% endfor %}{% if _has_rule_text %}
Rules:
{% for slug, rule in data.rules.items() %}{% if rule.text %}
  - **{{ slug }}**{% if rule.domain %} ({{ rule.domain }}{% if rule.scope %}, {{ rule.scope }}{% endif %}{% if rule.source %}, {{ rule.source }}{% endif %}){% endif %}
    {{ rule.text }} <<<<<<<<<<{{ ' ' }}{{ path }}.rules.{{ slug | bracket }}.text
{% endif %}{% endfor %}{% endif %}{% if data.themes %}
Themes: {{ (data.themes | join(', ') if data.themes is iterable and not data.themes is string else data.themes) }} <<<<<<<<<<{{ ' ' }}{{ path }}.themes
{% endif %}{% if data.tone %}
Tone: {{ data.tone }} <<<<<<<<<<{{ ' ' }}{{ path }}.tone
{% endif %}{% if data.writing_style %}
Writing Style: {{ data.writing_style }} <<<<<<<<<<{{ ' ' }}{{ path }}.writing_style
{% endif %}{% if data._cast and data._cast is mapping %}
Cast:
{% set _c1 = data._cast.get('name1') %}{% set _c2 = data._cast.get('name2') %}{% if _c1 %}
  - **{{ _c1.get('name', '?') }}**{% if _c1.get('role') %} ({{ _c1.role }}){% endif %}{% if _c1.get('description') %} — {{ _c1.description }}
{% endif %}{% endif %}{% if _c2 %}
  - **{{ _c2.get('name', '?') }}**{% if _c2.get('role') %} ({{ _c2.role }}){% endif %}{% if _c2.get('description') %} — {{ _c2.description }}
{% endif %}{% endif %}{% endif %}"""

T_CURRENT_SCENE = """### Current Scene
What: {{ data.what }} <<<<<<<<<<{{ ' ' }}{{ path }}.what
{% for state_name, state_data in [('Start', data.start), ('Now', data.now)] %}{{ state_name }}:
{% set chars = state_data.who.characters.values() | list if state_data.who.characters is mapping else state_data.who.characters %}{% if chars %}  Characters: {% for c in chars %}{{ c.name }} @ {{ c.location }}{% if not loop.last %}, {% endif %}{% endfor %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.who.characters
{% endif %}{% set grps = state_data.who.groups.values() | list if state_data.who.groups is mapping else state_data.who.groups %}{% if grps %}  Groups: {% for g in grps %}{{ g.name }} @ {{ g.location }}{% if not loop.last %}, {% endif %}{% endfor %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.who.groups
{% endif %}{% set els = state_data.who.elements if state_data.who.elements is defined else [] %}{% if els %}  Elements: {% for e in els %}{% if e is mapping %}{{ e.name }} @ {{ e.location }}{% else %}{{ e }}{% endif %}{% if not loop.last %}, {% endif %}{% endfor %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.who.elements
{% endif %}  When: {{ state_data.when.date }} {{ state_data.when.time }} ({{ state_data.when.specific_time }}) <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.when
  Where: {{ state_data.where }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.where
{% endfor %}"""

T_CHAR_LIST = """### Character List
{% for name, char_data in data.entries.items() %}{% if not name.startswith('_') %}- **{{ name }}**{% if char_data.relationships %} — {{ char_data.relationships.keys() | list | join(', ') }}{% endif %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% endif %}{% endfor %}"""

T_CHARACTERS = """### Characters
{% set _imp_thr = 50 %}{% if defaults %}{% set _imp_thr = defaults.CharacterMap.importance_detail_threshold | default(50) %}{% endif %}{% for name, d in data.entries.items() %}{% if not name.startswith('_') %}{% set _imp = (d.importance.score | int) if (d.importance and d.importance.score is defined) else _imp_thr %}{% if name in (_stale_entities | default([], true)) %}
**{{ name }}** [past chapters] (importance {{ _imp }}): {{ ((d.description.values() | list | join(' ')) if d.description is mapping else (d.description | join(' ') if d.description is iterable and not d.description is string else (d.description or ''))) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% elif _imp < _imp_thr %}
**{{ name }}** (importance {{ _imp }}): {{ ((d.description.values() | list | join(' ')) if d.description is mapping else (d.description | join(' ') if d.description is iterable and not d.description is string else (d.description or ''))) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% else %}
**{{ name }}** (importance {{ _imp }}{% if d.importance and d.importance.faction %}, {{ d.importance.faction }}{% endif %}) <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% if d.description %}Description: {{ ((d.description.values() | join('\\n  ')) if d.description is mapping else (d.description | join('\\n  ') if d.description is iterable and not d.description is string else d.description)) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.description
{% endif %}{% if d.status %}Status: {{ d.status }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.status
{% endif %}{% if d.biography %}Biography: {{ ((d.biography.values() | join('\\n  ')) if d.biography is mapping else (d.biography | join('\\n  ') if d.biography is iterable and not d.biography is string else d.biography)) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.biography
{% endif %}{% if d.traits %}Traits: {{ (d.traits.values() | list | join('; ')) if d.traits is mapping else (d.traits | join('; ') if d.traits is iterable and not d.traits is string else d.traits) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.traits
{% endif %}{% if d.voice %}Voice: {{ d.voice }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.voice
{% endif %}{% if d.quirks %}Quirks: {{ (d.quirks.values() | list | join('; ')) if d.quirks is mapping else (d.quirks | join('; ') if d.quirks is iterable and not d.quirks is string else d.quirks) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.quirks
{% endif %}{% if d.fears %}Fears: {{ (d.fears.values() | list | join('; ')) if d.fears is mapping else (d.fears | join('; ') if d.fears is iterable and not d.fears is string else d.fears) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.fears
{% endif %}{% if d.preferences %}{% if d.preferences is mapping %}{% set _pl = d.preferences.likes if d.preferences.likes is defined else [] %}{% set _pd = d.preferences.dislikes if d.preferences.dislikes is defined else [] %}{% if _pl or _pd %}Preferences: {% if _pl %}Likes: {{ _pl | join(', ') }}{% endif %}{% if _pl and _pd %}; {% endif %}{% if _pd %}Dislikes: {{ _pd | join(', ') }}{% endif %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.preferences
{% endif %}{% elif d.preferences is iterable and not d.preferences is string and d.preferences | length > 0 %}Preferences: {{ d.preferences | join(', ') }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.preferences
{% endif %}{% endif %}{% if d.attributes %}Attributes: {{ (d.attributes.values() | list | join('; ')) if d.attributes is mapping else (d.attributes | join('; ') if d.attributes is iterable and not d.attributes is string else d.attributes) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.attributes
{% endif %}{% if d.importance and d.importance.reason %}Importance reason: {{ d.importance.reason }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.importance.reason
{% endif %}{% if d.relationships %}Relationships:
{% for rel_name, rel_data in d.relationships.items() %}{% if not rel_name.startswith('_') %}{% if rel_data is mapping %}  - {{ rel_name }}: {{ rel_data.relation }}{% if rel_data.status %} ({{ rel_data.status }}){% endif %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.relationships.{{ rel_name }}
{% elif rel_data is iterable and not rel_data is string %}{% for rel in rel_data %}{% if rel is mapping %}  - {{ rel_name }}: {{ rel.relation }}{% if rel.status %} ({{ rel.status }}){% endif %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.relationships.{{ rel_name }}
{% else %}  - {{ rel_name }}: {{ rel }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.relationships.{{ rel_name }}
{% endif %}{% endfor %}{% else %}  - {{ rel_name }}: {{ rel_data }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.relationships.{{ rel_name }}
{% endif %}{% endif %}{% endfor %}{% endif %}{% endif %}{% endif %}{% endfor %}"""

T_GROUPS = """### Groups
{% set _imp_thr = 50 %}{% if defaults %}{% set _imp_thr = defaults.GroupMap.importance_detail_threshold | default(50) %}{% endif %}{% for name, d in data.entries.items() %}{% if not name.startswith('_') %}{% set _imp = (d.importance.score | int) if (d.importance and d.importance.score is defined) else _imp_thr %}{% if name in (_stale_entities | default([], true)) %}
**{{ name }}** [past chapters] (importance {{ _imp }}): {{ ((d.description.values() | list | join(' ')) if d.description is mapping else (d.description | join(' ') if d.description is iterable and not d.description is string else (d.description or ''))) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% elif _imp < _imp_thr %}
**{{ name }}** (importance {{ _imp }}): {{ ((d.description.values() | list | join(' ')) if d.description is mapping else (d.description | join(' ') if d.description is iterable and not d.description is string else (d.description or ''))) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% else %}
**{{ name }}** (importance {{ _imp }}{% if d.importance and d.importance.faction %}, {{ d.importance.faction }}{% endif %}) <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% if d.description %}Description: {{ ((d.description.values() | join('\\n  ')) if d.description is mapping else (d.description | join('\\n  ') if d.description is iterable and not d.description is string else d.description)) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.description
{% endif %}{% if d.purpose %}Purpose: {{ d.purpose }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.purpose
{% endif %}{% if d.culture %}Culture: {{ d.culture }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.culture
{% endif %}{% if d.resources %}Resources: {{ (d.resources.values() | list | join(', ')) if d.resources is mapping else (d.resources | join(', ') if d.resources is iterable and not d.resources is string else d.resources) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.resources
{% endif %}{% endif %}{% endif %}{% endfor %}"""

T_ELEMENTS = """### Elements
{% set _imp_thr = 50 %}{% if defaults %}{% set _imp_thr = defaults.ElementMap.importance_detail_threshold | default(50) %}{% endif %}{% for name, d in data.entries.items() %}{% if not name.startswith('_') %}{% set _imp = (d.importance.score | int) if (d.importance and d.importance.score is defined) else _imp_thr %}{% set _desc = ((d.description.values() | list | join(' ')) if d.description is mapping else (d.description if d.description is string else (d.description | join(' ') if d.description is iterable and not d.description is string else ''))) %}{% if name in (_stale_entities | default([], true)) %}
**{{ name }}** [{{ d.kind }}] [past chapters] (importance {{ _imp }}): {{ _desc.split('\\n')[0] }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% elif _imp < _imp_thr %}
**{{ name }}** [{{ d.kind }}] (importance {{ _imp }}): {{ _desc.split('\\n')[0] }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% else %}
**{{ name }}** [{{ d.kind }}] (importance {{ _imp }}{% if d.importance and d.importance.faction %}, {{ d.importance.faction }}{% endif %}) <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% if _desc %}Description: {{ _desc }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.description
{% endif %}{% if d.traits %}Traits: {{ (d.traits.values() | list | join('; ')) if d.traits is mapping else (d.traits | join('; ') if d.traits is iterable and not d.traits is string else d.traits) }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.traits
{% endif %}{% if d.importance and d.importance.reason %}Importance reason: {{ d.importance.reason }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.importance.reason
{% endif %}{% if d.relationships %}Relationships:
{% for rel_name, rel_data in d.relationships.items() %}{% if not rel_name.startswith('_') %}{% if rel_data is mapping %}  - {{ rel_name }}: {{ rel_data.relation }}{% if rel_data.status %} ({{ rel_data.status }}){% endif %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.relationships.{{ rel_name }}
{% elif rel_data is iterable and not rel_data is string %}{% for rel in rel_data %}{% if rel is mapping %}  - {{ rel_name }}: {{ rel.relation }}{% if rel.status %} ({{ rel.status }}){% endif %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.relationships.{{ rel_name }}
{% else %}  - {{ rel_name }}: {{ rel }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.relationships.{{ rel_name }}
{% endif %}{% endfor %}{% else %}  - {{ rel_name }}: {{ rel_data }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}.relationships.{{ rel_name }}
{% endif %}{% endif %}{% endfor %}{% endif %}{% endif %}{% endif %}{% endfor %}"""

T_EVENTS = """### Events
{% for category_name, category_data in [('Offscreen Events', data.offscreen), ('Scenes', data.scenes), ('Chapters', data.chapters if data.chapters is defined else {})] %}{% if category_data and category_data is mapping %}#### {{ category_name }}
{% for name, event_data in category_data.items() %}{% if not name.startswith('_') and event_data is mapping %}{% set _imp = (event_data.importance.score | int) if (event_data.importance and event_data.importance.score is defined) else 50 %}{% set _line_sum = (event_data.summary.split('\\n')[0] if event_data.summary else 'N/A') %}- **{{ name }}** (importance {{ _imp }}): {{ _line_sum }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ category_name | lower | replace(' ', '_') }}.{{ name | bracket }}
{% endif %}{% endfor %}{% endif %}{% endfor %}"""

T_CHAPTERS = """### Chapters
{% set _chapters = (data.values() | list) if data is mapping else data %}{% for chapter in _chapters %}{% if chapter is mapping %}
**{{ chapter.title }}** (chapter {{ loop.index }}) <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}]
{% if chapter.status %}Status: {{ chapter.status }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].status
{% endif %}{% if chapter.scenes %}Scenes: {{ (chapter.scenes.values() | list | join(', ')) if chapter.scenes is mapping else (chapter.scenes | join(', ') if chapter.scenes is iterable and not chapter.scenes is string else chapter.scenes) }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].scenes
{% endif %}{% if chapter.summary %}Summary: {{ chapter.summary }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].summary
{% endif %}{% if chapter.key_changes %}Key Changes:
{% set _kcs = (chapter.key_changes.values() | list) if chapter.key_changes is mapping else (chapter.key_changes or []) %}{% for change in _kcs %}  - {% if change is mapping %}{{ change.description }}{% if change.scene %} (in {{ change.scene }}){% endif %}{% else %}{{ change }}{% endif %} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].key_changes[{{ loop.index0 }}]
{% endfor %}{% endif %}{% else %}
**{{ chapter }}** (chapter {{ loop.index }}) <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}]
{% endif %}{% endfor %}"""

T_ARCS = """### Arcs
{% set _arcs = (data.values() | list) if data is mapping else data %}{% for arc in _arcs %}{% if arc is mapping %}
**{{ arc.title }}** (arc {{ loop.index }}) <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}]
{% if arc.status %}Status: {{ arc.status }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].status
{% endif %}{% if arc.starting_chapter is defined and arc.ending_chapter is defined %}Span: chapters {{ arc.starting_chapter }}-{{ arc.ending_chapter }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].starting_chapter
{% endif %}{% if arc.chapters %}Chapters: {{ (arc.chapters.values() | list | join(', ')) if arc.chapters is mapping else (arc.chapters | join(', ') if arc.chapters is iterable and not arc.chapters is string else arc.chapters) }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].chapters
{% endif %}{% if arc.summary %}Summary: {{ arc.summary }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].summary
{% endif %}{% if arc.plot_threads and arc.plot_threads is iterable and not arc.plot_threads is string %}Plot Threads: {{ ((arc.plot_threads.values() | list) if arc.plot_threads is mapping else arc.plot_threads) | join('; ') }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].plot_threads
{% endif %}{% if arc.character_arcs %}Character Arcs: {{ arc.character_arcs }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].character_arcs
{% endif %}{% if arc.relationship_shifts %}Relationship Shifts: {{ arc.relationship_shifts }} <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}].relationship_shifts
{% endif %}{% else %}
**{{ arc }}** (arc {{ loop.index }}) <<<<<<<<<<{{ ' ' }}{{ path }}[{{ loop.index0 }}]
{% endif %}{% endfor %}"""

T_KNOWLEDGE = """### Knowledge
{% if data.entries %}{% for slug, item in data.entries.items() %}{% if not slug.startswith('_') %}- **{{ slug }}** ({{ item.type }}, {{ item.status }}{% if item.importance and item.importance.score is defined %}, {{ item.importance.score }}{% endif %}): {{ item.fact }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ slug | bracket }}
{% endif %}{% endfor %}{% else %}N/A{% endif %}"""

T_LINES = """### Retrieved Lines
{% for i in range(data.messages | length) %}{% set msg = data.messages[i] %}{% set meta = data.metadata[i] if i < data.metadata | length else {} %}{% set msg_idx = meta.message_idx if meta.message_idx is defined else 0 %}{% set para_idx = meta.paragraph_idx if meta.paragraph_idx is defined else 0 %}{% set sent_idx = meta.sentence_idx if meta.sentence_idx is defined else 0 %}{% set scene_id = meta.scene_id if meta.scene_id is defined else '' %}{% set scene_number = meta.scene_number if meta.scene_number is defined and meta.scene_number is not none else '' %}{% set chapter_number = meta.chapter_number if meta.chapter_number is defined and meta.chapter_number is not none else '' %}[{{ loop.index }}] {% if scene_id and scene_names.get(scene_id) %}{{ scene_names.get(scene_id) }} — {% elif scene_number %}Scene {{ scene_number }} — {% elif chapter_number %}Ch.{{ chapter_number }} — {% endif %}Msg {{ msg_idx + 1 }}, Para {{ para_idx + 1 }}: {{ msg }}
{% endfor %}"""

T_SCENE = """### Scene
**{{ data.title if data.title else 'N/A' }}** <<<<<<<<<<{{ ' ' }}{{ path }}.title
{% if data.start %}Start: {{ data.start.date }} {{ data.start.time }} ({{ data.start.specific_time }}) <<<<<<<<<<{{ ' ' }}{{ path }}.start
{% endif %}{% if data.end %}End: {{ data.end.date }} {{ data.end.time }} ({{ data.end.specific_time }}) <<<<<<<<<<{{ ' ' }}{{ path }}.end
{% endif %}{% if data.summary %}Summary: {{ data.summary }} <<<<<<<<<<{{ ' ' }}{{ path }}.summary
{% endif %}{% if data.participants %}Participants:
{% for p_name, p_data in data.participants.items() %}{% if not p_name.startswith('_') %}  - {{ p_name }}{% if p_data is mapping and p_data.importance %} (importance {{ p_data.importance.score }}){% endif %} <<<<<<<<<<{{ ' ' }}{{ path }}.participants.{{ p_name | bracket }}
{% endif %}{% endfor %}{% endif %}"""

T_EVENT = """### Event
**{{ data.name }}** <<<<<<<<<<{{ ' ' }}{{ path }}.name
{% if data.start %}When: {{ data.start.date }} <<<<<<<<<<{{ ' ' }}{{ path }}.start
{% endif %}{% if data.summary %}Summary: {{ data.summary }} <<<<<<<<<<{{ ' ' }}{{ path }}.summary
{% endif %}{% if data.catalyst %}Catalyst: {{ data.catalyst }} <<<<<<<<<<{{ ' ' }}{{ path }}.catalyst
{% endif %}{% if data.outcome %}Outcome: {{ data.outcome }} <<<<<<<<<<{{ ' ' }}{{ path }}.outcome
{% endif %}"""

T_ELEMENT_LIST = """### Element List
{% for name, d in data.entries.items() %}{% if not name.startswith('_') %}- **{{ name }}** [{{ d.kind }}] (importance {{ d.importance.score if d.importance and d.importance.score is defined else 'N/A' }}) <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% endif %}{% endfor %}"""

T_GROUP_LIST = """### Group List
{% for name, d in data.entries.items() %}{% if not name.startswith('_') %}- **{{ name }}** (importance {{ d.importance.score if d.importance and d.importance.score is defined else 'N/A' }}) <<<<<<<<<<{{ ' ' }}{{ path }}.{{ name | bracket }}
{% endif %}{% endfor %}"""

T_CURRENT_SCENE_NOW = """### Scene Focus
{% for state_name, state_data in [('Start', data.start), ('Now', data.now)] %}{{ state_name }}: {{ data.what }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}
{% set chars = state_data.who.characters.values() | list if state_data.who.characters is mapping else state_data.who.characters %}{% if chars %}  Characters: {% for c in chars %}{{ c.name }} @ {{ c.location }}{% if not loop.last %}, {% endif %}{% endfor %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.who.characters
{% endif %}{% set grps = state_data.who.groups.values() | list if state_data.who.groups is mapping else state_data.who.groups %}{% if grps %}  Groups: {% for g in grps %}{{ g.name }} @ {{ g.location }}{% if not loop.last %}, {% endif %}{% endfor %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.who.groups
{% endif %}{% set els = state_data.who.elements if state_data.who.elements is defined else [] %}{% if els %}  Elements: {% for e in els %}{% if e is mapping %}{{ e.name }} @ {{ e.location }}{% else %}{{ e }}{% endif %}{% if not loop.last %}, {% endif %}{% endfor %} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.who.elements
{% endif %}{% if state_data.when %}  When: {{ state_data.when.date }} {{ state_data.when.time }} ({{ state_data.when.specific_time }}) <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.when
{% endif %}{% if state_data.where %}  Where: {{ state_data.where }} <<<<<<<<<<{{ ' ' }}{{ path }}.{{ state_name | lower }}.where
{% endif %}{% endfor %}"""

# ── Render ─────────────────────────────────────────────────────────────

def _first_scene(data):
    """Get the first scene entry for testing the scene template."""
    scenes = data.get("events", {}).get("scenes", {})
    if scenes and isinstance(scenes, dict):
        for k, v in scenes.items():
            if not k.startswith('_') and isinstance(v, dict):
                v = dict(v)
                if 'title' not in v:
                    v['title'] = k
                return v
    return {}

def _first_offscreen(data):
    """Get the first offscreen event entry for testing the event template."""
    offscreen = data.get("events", {}).get("offscreen", {})
    if offscreen and isinstance(offscreen, dict):
        for k, v in offscreen.items():
            if not k.startswith('_') and isinstance(v, dict):
                v = dict(v)
                if 'name' not in v:
                    v['name'] = k
                return v
    return {}

def main():
    env = _get_jinja_env()
    data = {
        "general_info": load("general_info") or {},
        "current_scene": load("current_scene") or {},
        "characters": load("characters") or {"entries": {}},
        "groups": load("groups") or {"entries": {}},
        "elements": load("elements") or {"entries": {}},
        "events": load("events") or {},
        "arcs": load("arcs") or {},
        "knowledge": load("knowledge") or {"entries": {}},
    }

    tests = [
        ("general_info", T_GENERAL_INFO, data["general_info"], "general_info"),
        ("current_scene", T_CURRENT_SCENE, data["current_scene"], "current_scene"),
        ("current_scene_now", T_CURRENT_SCENE_NOW, data["current_scene"], "current_scene"),
        ("character_list", T_CHAR_LIST, data["characters"], "characters"),
        ("characters", T_CHARACTERS, data["characters"], "characters"),
        ("group_list", T_GROUP_LIST, data["groups"], "groups"),
        ("groups", T_GROUPS, data["groups"], "groups"),
        ("element_list", T_ELEMENT_LIST, data["elements"], "elements"),
        ("elements", T_ELEMENTS, data["elements"], "elements"),
        ("events", T_EVENTS, data["events"], "events"),
        ("scene", T_SCENE, _first_scene(data), "events.scenes"),
        ("event", T_EVENT, _first_offscreen(data), "events.offscreen"),
        ("chapters", T_CHAPTERS, data["events"].get("chapters", {}), "chapters"),
        ("arcs", T_ARCS, data["arcs"], "arcs"),
        ("knowledge", T_KNOWLEDGE, data["knowledge"], "knowledge"),
        ("lines", T_LINES, {"messages": [], "metadata": []}, "lines"),
    ]

    for ttype, tmpl_str, d, path in tests:
        ctx = {
            "data": d,
            "path": path,
            "subjects": data,
            "metadata": [],
            "_stale_entities": [],
            "scene_names": {},
        }
        try:
            tmpl = env.from_string(tmpl_str)
            rendered = tmpl.render(**ctx).strip()
        except Exception as e:
            rendered = f"ERROR: {e}"

        print(f"{'=' * 60}")
        print(f"### {ttype}")
        print(f"{'=' * 60}")
        print(rendered if rendered else "(empty)")
        print()

if __name__ == "__main__":
    main()