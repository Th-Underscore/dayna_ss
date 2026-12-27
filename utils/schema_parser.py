from __future__ import annotations

import json
import jsonc
import re
from enum import IntEnum
from pathlib import Path
from typing import Any, Union, get_origin, get_args

from .path_utils import strip_underscore_keys

from .helpers import (
    _ERROR,
    _HILITE,
    _RESET,
    split_keys_to_list,
)
from .log import log

# Basic type mapping
TYPE_MAP = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "any": Any,
}


class Action(IntEnum):
    ADD_NEW = 1
    PERFORM_GATE_CHECK = 2
    QUERY_BRANCH_FOR_CHANGES = 3
    PERFORM_UPDATE = 4
    CHECK_ARCHIVE = 5
    SELECT_ENTRIES_TO_UPDATE = 6
    CRYSTALLIZE = 7


class Trigger(IntEnum):
    ALWAYS = 0
    ON_NEW_SCENE = 1
    ON_EXISTING_SCENE = 2


class ParsedSchemaField:
    """Represents a field under a class parsed from the schema."""

    def __init__(self, name: str, type_hint: Any, default: Any = None):
        self.name = name
        self._type = type_hint
        self.type: ParsedSchemaClass | type | None = None  # Will be resolved after parsing
        self.default = default
        self.no_update: bool = False
    
    def __repr__(self):
        return f"ParsedSchemaField(name={self.name}, type={self.type}, default={self.default}, no_update={self.no_update})"


class ParsedSchemaClass:
    """Represents a class structure parsed from the schema.

    This class serves a dual purpose based on the `definition_type` string,
    acting as a container for either a complex object or a single type alias.

    ### Structure

    - If `definition_type` is "dataclass":\n
      It represents an object-like structure with multiple named properties.
      - Key Attribute: `self._fields_dict: dict[str, ParsedSchemaField]`\n
          A dictionary mapping field names to their ParsedSchemaField definitions.

    - If `definition_type` is "alias":\n
      It represents a type definition or an alias that wraps another single type.
      - Key Attribute: `self._field: ParsedSchemaField`\n
          A single ParsedSchemaField object defining the wrapped type.
          This is primarily used for customizations, e.g. adding specific defaults to a field.

    The link between these structures is the `ParsedSchemaField` class, which
    defines a property's type recursively.

    - `ParsedSchemaField.type: type | ParsedSchemaClass`.\n
        The `type` attribute can be a standard Python type (`str`, `int`, `list`, etc.) or
        another `ParsedSchemaClass`, allowing for nested structures.

    ### Summary

    ```
    # A ParsedSchemaClass for an object-like structure
    ParsedSchemaClass(definition_type="dataclass"):
        _fields_dict: dict[str, ParsedSchemaField]

    # A ParsedSchemaClass for a type alias
    ParsedSchemaClass(definition_type="alias"):
        _field: ParsedSchemaField

    # A field, which defines a type that can be primitive or another schema class
    ParsedSchemaField:
        type: type | ParsedSchemaClass
    ```
    """

    def __init__(
        self,
        name: str,
        definition_type: str,
        parser: SchemaParser,
        fields: list[ParsedSchemaField] | None = None,
        field: ParsedSchemaField | None = None,
        defaults: dict[str, Any] | None = None,
        triggers: dict[Trigger | str, list[tuple[Action, dict | None]]] | None = None,
    ):
        self.name = name
        self.definition_type = definition_type
        self.parser = parser
        self.defaults = defaults or {}
        self.trigger_map = triggers or {}  # tuple of (Action, optional override_config dict)

        self._fields: dict[str, ParsedSchemaField] | None = None  # Parsed fields for "dataclass" type
        self._field: ParsedSchemaField | None = None  # Parsed type for "alias" type

        if self.definition_type == "dataclass":
            if not fields:
                raise ValueError(f"ParsedSchemaClass '{name}' of type 'dataclass' must have fields defined.")
            self._fields = {f.name: f for f in fields}
        elif self.definition_type == "alias":
            if not field:
                raise ValueError(f"ParsedSchemaClass '{name}' of type 'alias' must have a field defined.")
            self._field = field

        self.no_update: bool = False
        self.gate_check_prompt_template: str | None = None
        self.branch_query_prompt_template: str | None = None
        self.update_prompt_template: str | None = None
        self.branch_update_prompt_template: str | None = None
        self.new_entry_query_prompt_template: str | None = None
        self.new_entry_prompt_template: str | None = None
        self.do_expand_into_dict: bool = True
        self.relationship_format: dict[str, Any] = {}
        self.initial_population: dict[str, Any] | None = None

        # Add default values to fields where applicable and parse specific flags/templates from defaults
        for field_name_or_flag, value in self.defaults.items():
            if field_name_or_flag == "no_update":
                self.no_update = bool(value)
            elif field_name_or_flag == "gate_check_prompt_template":
                self.gate_check_prompt_template = str(value)
            elif field_name_or_flag == "branch_query_prompt_template":
                self.branch_query_prompt_template = str(value)
            elif field_name_or_flag == "branch_update_prompt_template":
                self.branch_update_prompt_template = str(value)
            elif field_name_or_flag == "new_entry_query_prompt_template":
                self.new_entry_query_prompt_template = str(value)
            elif field_name_or_flag == "new_entry_prompt_template":
                self.new_entry_prompt_template = str(value)
            elif field_name_or_flag == "update_prompt_template":
                self.update_prompt_template = str(value)
            elif field_name_or_flag == "do_expand_into_dict":
                self.do_expand_into_dict = bool(value)
            elif field_name_or_flag == "initial_population":
                self.initial_population = value
            elif field_name_or_flag == "relationship_format":
                self.relationship_format = value
            # Field-specific defaults (like descriptions)
            elif self.definition_type == "dataclass" and fields:
                for field_obj in fields:
                    if field_obj.name == field_name_or_flag:
                        field_obj.default = value
                        break

    def get_fields(self) -> list[ParsedSchemaField]:
        """Mimics dataclasses.fields() for 'dataclass' type. Returns empty list for 'alias' type."""
        if self.definition_type == "dataclass":
            return list(self._fields.values())
        return []

    def get_field(self, name: str | None = None) -> ParsedSchemaField:
        """Get a specific field by name for 'dataclass' type. Always returns self._field for 'alias' type."""
        if self.definition_type == "dataclass":
            return self._fields.get(name)
        return self._field
    
    def get_relationship_fields(self) -> dict[str, dict]:
        """Get relationship field definitions from schema defaults.
        
        Returns:
            Dict mapping field names to relationship config:
            {
                "relationships": {
                    "target_type": "character",
                    "bidirectional": true,
                    "relationship_definition": "CharacterRelationship"
                }
            }
        """
        return self.relationship_format or {}

    def _type_to_json_schema_dict(
        self, type_hint: ParsedSchemaClass | type, all_definitions_map: dict, field_name: str | None = None
    ) -> dict:
        """Converts a Python type hint (potentially a ParsedSchemaClass) to a JSON schema dict."""
        schema: dict[str, Any] = {}
        description = self.defaults.get(f"{field_name}_placeholder") or self.defaults.get("field_placeholder")
        if description:
            schema["description"] = description
        options = self.defaults.get(f"{field_name}_options") or self.defaults.get("field_options")
        if options:
            schema["enum"] = options
        field_range = self.defaults.get(f"{field_name}_range") or self.defaults.get("field_range")
        if field_range and type_hint in (int, float):
            schema["minimum"] = field_range[0]
            schema["maximum"] = field_range[1]

        if isinstance(type_hint, ParsedSchemaClass):
            # This is a reference to another defined type
            if type_hint.name in all_definitions_map:
                schema["$ref"] = f"#/definitions/{type_hint.name}"
            else:
                schema.update(type_hint.to_json_schema_dict(all_definitions_map))
        elif type_hint is str:
            schema["type"] = "string"
        elif type_hint is int:
            schema["type"] = "integer"
        elif type_hint is float:
            schema["type"] = "number"
        elif type_hint is bool:
            schema["type"] = "boolean"
        elif hasattr(type_hint, "__origin__"):
            origin = type_hint.__origin__
            args = getattr(type_hint, "__args__", tuple())
            if origin is list and args:
                schema["type"] = "array"
                schema["items"] = self._type_to_json_schema_dict(args[0], all_definitions_map)
            elif origin is dict and len(args) == 2:
                # JSON schema for dicts is typically an object with string keys
                # For 'additionalProperties', describe the type of the values
                schema["type"] = "object"
                schema["additionalProperties"] = self._type_to_json_schema_dict(args[1], all_definitions_map)
        elif type_hint is Any or type_hint is None:
            pass
        else:
            # Fallback for unknown types: treat as string or object
            log.info(
                f"{_ERROR}Warning: Unhandled type '{type_hint}' in _type_to_json_schema_dict. Returning empty schema.{_RESET}"
            )

        if field_name and field_name.startswith("_"):  # Internal field
            schema["readOnly"] = True

        return schema

    def to_json_schema_dict(self, all_definitions_map: dict) -> dict:
        """Converts this ParsedSchemaClass instance to a JSON schema dictionary."""
        if self.definition_type == "dataclass":
            properties = {}
            required_fields = []  # Assuming all fields are required unless a default is present or explicitly marked optional

            for field_obj in self.get_fields():
                properties[field_obj.name] = self._type_to_json_schema_dict(field_obj.type, all_definitions_map, field_obj.name)
                if field_obj.name.startswith("_"):  # Internal fields optional
                    continue
                is_explicitly_optional = False  # Placeholder for more advanced optionality check
                if not is_explicitly_optional:
                    required_fields.append(field_obj.name)

            schema_dict = {"type": "object", "properties": properties}
            if required_fields:
                schema_dict["required"] = required_fields
            return schema_dict

        elif self.definition_type == "alias":
            # For an 'alias' type, the ParsedSchemaClass itself represents the type.
            # Its 'name' is the definition name, and its '_field.type' is the actual type.
            if self._field and self._field.type:
                return self._type_to_json_schema_dict(self._field.type, all_definitions_map, self.name)
            else:
                log.info(
                    f"{_ERROR}Warning: 'alias' type ParsedSchemaClass '{self.name}' has no _field.type. Returning empty schema.{_RESET}"
                )
                return {}

        log.info(
            f"{_ERROR}Warning: Unknown definition_type '{self.definition_type}' for '{self.name}'. Returning empty schema.{_RESET}"
        )
        return {}

    def generate_example_json(self, all_definitions_map: dict, depth: int = 0, max_depth: int = 5) -> Any:
        """Generate an example JSON-like structure based on this schema class."""
        if depth > max_depth:
            return f"<max_depth_reached_for_{self.name}>"

        if self.definition_type == "dataclass":
            example_obj = {}
            for field_obj in self.get_fields():
                field_type = field_obj.type
                field_name = field_obj.name
                if field_obj.default is not None:
                    pass  # TODO: Handle default values
                    # example_obj[field_name] = copy.copy(field_obj.default)
                elif field_name.startswith("_"):  # Internal field
                    continue
                else:
                    # Try to get description from parent class's defaults to use as example value
                    field_placeholder = self.defaults.get(f"{field_name}_placeholder")

                    if field_placeholder is not None:
                        if field_type is str:
                            field_options = self.defaults.get(f"{field_name}_options") or self.defaults.get("field_options")
                            if field_options:
                                example_obj[field_name] = field_options[len(field_options) // 2]
                            else:
                                example_obj[field_name] = f"{field_name}_example_string"
                        elif field_type is int:
                            field_range = self.defaults.get(f"{field_name}_range") or self.defaults.get("field_range")
                            example_obj[field_name] = (field_range[0] + field_range[1]) // 2 if field_range else 0
                        elif field_type is float:
                            field_range = self.defaults.get(f"{field_name}_range") or self.defaults.get("field_range")
                            example_obj[field_name] = (field_range[0] + field_range[1]) / 2 if field_range else 0.0
                        elif field_type is bool:
                            example_obj[field_name] = True
                        elif isinstance(field_type, ParsedSchemaClass):  # Nested class, recurse
                            example_obj[field_name] = field_type.generate_example_json(
                                all_definitions_map, depth + 1, max_depth
                            )
                        elif hasattr(field_type, "__origin__"):
                            origin = field_type.__origin__
                            args = getattr(field_type, "__args__", tuple())
                            if origin is list and args:
                                item_type = args[0]
                                if isinstance(item_type, ParsedSchemaClass):
                                    example_obj[field_name] = [
                                        item_type.generate_example_json(all_definitions_map, depth + 1, max_depth)
                                    ]
                                elif item_type is int:
                                    item_range = self.defaults.get(f"{field_name}_range") or self.defaults.get("field_range")
                                    example_obj[field_name] = [(item_range[0] + item_range[1]) // 2] if item_range else [0]
                                elif item_type is float:
                                    item_range = self.defaults.get(f"{field_name}_range") or self.defaults.get("field_range")
                                    example_obj[field_name] = [(item_range[0] + item_range[1]) / 2] if item_range else [0.0]
                                elif item_type is bool:
                                    example_obj[field_name] = [True]
                                else:
                                    example_obj[field_name] = [f"{field_name}_example_string"]
                        else:  # Fallback for other types if description not used
                            example_obj[field_name] = f"<{field_placeholder}>"  # Use description as placeholder

                    # If description wasn't used or applicable for the primitive type, or if it's a complex type
                    if field_name not in example_obj:
                        if isinstance(field_type, ParsedSchemaClass):
                            example_obj[field_name] = field_type.generate_example_json(
                                all_definitions_map, depth + 1, max_depth
                            )
                        elif field_type is str:
                            example_obj[field_name] = f"{field_name}_example_string"
                        elif field_type is int:
                            example_obj[field_name] = 0
                        elif field_type is float:
                            example_obj[field_name] = 0.0
                        elif field_type is bool:
                            example_obj[field_name] = True

                # This part handles generics if not already handled by description logic
                if field_name not in example_obj:
                    if hasattr(field_type, "__origin__"):
                        origin = field_type.__origin__
                        args = getattr(field_type, "__args__", tuple())
                        if origin is list and args:
                            item_type = args[0]
                            if isinstance(item_type, ParsedSchemaClass):
                                example_obj[field_name] = [
                                    item_type.generate_example_json(all_definitions_map, depth + 1, max_depth)
                                ]
                            elif item_type is str:
                                example_obj[field_name] = ["string_example_in_list"]
                            elif item_type is int:
                                example_obj[field_name] = [0]
                            elif item_type is float:
                                example_obj[field_name] = [0.0]
                            elif item_type is bool:
                                example_obj[field_name] = [True]
                            elif item_type is Any:
                                example_obj[field_name] = ["any_value_in_list"]
                            else:
                                example_obj[field_name] = [f"<example_for_{str(item_type)}>"]
                        elif origin is dict and len(args) == 2:
                            key_example = f"{field_name}_key_example"
                            rel_spec = (self.relationship_format or {}).get(field_name)
                            if isinstance(rel_spec, dict) and rel_spec.get("dynamic_options"):
                                target = rel_spec.get("target_type")
                                targets = target if isinstance(target, list) else [target]
                                targets = [str(t) for t in targets if t]
                                key_example = f"<existing_{'|'.join(targets)}_key>"

                            value_type = args[1]
                            if isinstance(value_type, ParsedSchemaClass):
                                example_obj[field_name] = {
                                    key_example: value_type.generate_example_json(all_definitions_map, depth + 1, max_depth)
                                }
                            elif value_type is str:
                                example_obj[field_name] = {key_example: "value_string_example"}
                            elif value_type is int:
                                example_obj[field_name] = {key_example: 0}
                            elif value_type is float:
                                example_obj[field_name] = {key_example: 0.0}
                            elif value_type is bool:
                                example_obj[field_name] = {key_example: True}
                            elif value_type is Any:
                                example_obj[field_name] = {key_example: "any_value_in_dict"}
                            else:
                                example_obj[field_name] = {key_example: f"<example_for_{str(value_type)}>"}
                        else:
                            example_obj[field_name] = f"<unhandled_generic_type_{str(field_type)}>"
                    elif field_type is Any:
                        example_obj[field_name] = "any_value_example"
                    elif field_type is None:
                        example_obj[field_name] = None
                    else:
                        example_obj[field_name] = f"<unknown_type_{str(field_type)}>"
            return example_obj

        elif self.definition_type == "alias":
            if self._field:
                field_obj = self._field
                field_type = field_obj.type
                field_options = self.defaults.get("field_options")
                field_placeholder = self.defaults.get("field_placeholder")

                if field_options and field_type is str:
                    return field_options[len(field_options) // 2]
                if field_type is int:
                    field_range = self.defaults.get("field_range")
                    return (field_range[0] + field_range[1]) // 2 if field_range else 0
                if field_type is float:
                    field_range = self.defaults.get("field_range")
                    return (field_range[0] + field_range[1]) / 2 if field_range else 0.0
                if field_type is bool:
                    return True
                if field_type is str:
                    return f"{self.name.lower()}_example_string"
                if field_placeholder is not None:
                    if isinstance(field_type, ParsedSchemaClass):  # Nested class, recurse
                        return field_type.generate_example_json(all_definitions_map, depth + 1, max_depth)
                    elif hasattr(field_type, "__origin__"):  # Handle generics like list/dict
                        pass  # TODO: Handle generics
                    else:  # Fallback for other types if description not used
                        return f"<{field_placeholder}>"
                if field_obj.default is not None:
                    return jsonc.loads(json.dumps(field_obj.default))
                if isinstance(field_type, ParsedSchemaClass):
                    return field_type.generate_example_json(all_definitions_map, depth + 1, max_depth)
                elif field_type is str:
                    return "string_example"
                elif field_type is int:
                    return 1
                elif field_type is float:
                    return 1.0
                elif field_type is bool:
                    return False
                elif hasattr(field_type, "__origin__"):
                    origin = field_type.__origin__
                    args = getattr(field_type, "__args__", tuple())
                    if origin is list and args:
                        item_type = args[0]
                        if isinstance(item_type, ParsedSchemaClass):
                            return [item_type.generate_example_json(all_definitions_map, depth + 1, max_depth)]
                        elif item_type is str:
                            return ["string_example_in_list"]
                        elif item_type is int:
                            return [1]
                        elif item_type is float:
                            return [1.0]
                        elif item_type is bool:
                            return [False]
                        elif item_type is Any:
                            return ["any_value_in_list"]
                        else:
                            return [f"<example_for_{str(item_type)}_in_list>"]
                    elif origin is dict and len(args) == 2:
                        key_example = "key_example"
                        value_type = args[1]
                        if isinstance(value_type, ParsedSchemaClass):
                            return {key_example: value_type.generate_example_json(all_definitions_map, depth + 1, max_depth)}
                        elif value_type is str:
                            return {key_example: "value_string_example"}
                        elif value_type is int:
                            return {key_example: 1}
                        elif value_type is float:
                            return {key_example: 1.0}
                        elif value_type is bool:
                            return {key_example: False}
                        elif value_type is Any:
                            return {key_example: "any_value_in_dict"}
                        else:
                            return {key_example: f"<example_for_{str(value_type)}_in_dict>"}
                    else:
                        return f"<unhandled_generic_type_{str(field_type)}>"
                elif field_type is Any:
                    return "any_value_example"
                else:
                    return f"<unknown_type_{str(field_type)}>"
            return f"<empty_definition_{self.name}>"

        return f"<unknown_definition_type_{self.definition_type}_for_{self.name}>"

    def generate_example_comments(self, all_definitions_map: dict, depth: int = 0, max_depth: int = 5) -> dict | None:
        """Build a jsonc comments tree for this schema class, parallel to generate_example_json.

        Each field gets a comment from its placeholder and/or options. Nested dataclasses
        get recursive sub-comments.
        """
        if depth > max_depth:
            return None
        if self.definition_type != "dataclass":
            return None

        comments: dict = {}
        for field_obj in self.get_fields():
            field_name = field_obj.name
            if field_name.startswith("_"):
                continue
            field_type = field_obj.type

            placeholder = self.defaults.get(f"{field_name}_placeholder")
            options = self.defaults.get(f"{field_name}_options") or self.defaults.get("field_options")

            # For alias-typed fields, fall back to the alias's own field_placeholder/field_options
            if not placeholder and isinstance(field_type, ParsedSchemaClass) and field_type.definition_type == "alias":
                placeholder = field_type.defaults.get("field_placeholder")
                if not options:
                    options = field_type.defaults.get("field_options")

            comment_text = None
            if placeholder:
                comment_text = str(placeholder)
                if options:
                    comment_text += " (" + " | ".join(str(o) for o in options) + ")"
            elif options:
                comment_text = "(" + " | ".join(str(o) for o in options) + ")"

            sub_comments = None
            if isinstance(field_type, ParsedSchemaClass):
                resolve_target = field_type
                while resolve_target.definition_type == "alias" and resolve_target._field and isinstance(resolve_target._field.type, ParsedSchemaClass):
                    resolve_target = resolve_target._field.type
                sub_comments = resolve_target.generate_example_comments(all_definitions_map, depth + 1, max_depth)
            elif hasattr(field_type, "__origin__"):
                origin = field_type.__origin__
                args = getattr(field_type, "__args__", tuple())
                if origin is list and args:
                    item_type = args[0]
                    if isinstance(item_type, ParsedSchemaClass):
                        item_comments = item_type.generate_example_comments(all_definitions_map, depth + 1, max_depth)
                        if item_comments:
                            sub_comments = {0: (None, item_comments)}
                elif origin is dict and len(args) == 2:
                    value_type = args[1]
                    if isinstance(value_type, ParsedSchemaClass):
                        if value_type.definition_type == "alias":
                            # Peel through nested aliases to reach the innermost type
                            inner = value_type
                            while inner.definition_type == "alias" and inner._field and isinstance(inner._field.type, ParsedSchemaClass):
                                inner = inner._field.type
                            final_type = inner._field.type if inner._field else None
                            if isinstance(final_type, ParsedSchemaClass):
                                # Resolved to a dataclass (e.g. alias → alias → Dataclass)
                                item_comments = final_type.generate_example_comments(all_definitions_map, depth + 1, max_depth)
                                if item_comments:
                                    key = f"{field_name}_key_example"
                                    sub_comments = {key: (None, item_comments)}
                            elif final_type is not None and hasattr(final_type, "__origin__") and final_type.__origin__ is list:
                                # Resolved to a list of dataclasses (e.g. alias → list[Dataclass])
                                item_type = final_type.__args__[0] if final_type.__args__ else None
                                if isinstance(item_type, ParsedSchemaClass):
                                    item_comments = item_type.generate_example_comments(all_definitions_map, depth + 1, max_depth)
                                    if item_comments:
                                        key = f"{field_name}_key_example"
                                        sub_comments = {key: (None, {0: (None, item_comments)})}
                            else:
                                # Simple string/other type → use field_options/field_placeholder
                                v_options = value_type.defaults.get("field_options")
                                v_placeholder = value_type.defaults.get("field_placeholder")
                                v_comment = None
                                if v_placeholder:
                                    v_comment = str(v_placeholder)
                                    if v_options:
                                        v_comment += " (" + " | ".join(str(o) for o in v_options) + ")"
                                elif v_options:
                                    v_comment = "(" + " | ".join(str(o) for o in v_options) + ")"
                                if v_comment:
                                    key = f"{field_name}_key_example"
                                    sub_comments = {key: (v_comment, None)}
                        else:
                            value_comments = value_type.generate_example_comments(all_definitions_map, depth + 1, max_depth)
                            if value_comments:
                                key = f"{field_name}_key_example"
                                sub_comments = {key: (None, value_comments)}

            if comment_text or sub_comments:
                comments[field_name] = (comment_text, sub_comments)

        return comments if comments else None

    def __repr__(self):
        if self.definition_type == "alias":
            return f"ParsedSchemaClass(name='{self.name}', type='alias', field_type='{self._field}')"
        return f"ParsedSchemaClass(name='{self.name}', type='dataclass')"


class SchemaParser:
    """Loads and parses the subjects JSON schema."""

    def __init__(self, schema_path: str | Path, include_descriptions: bool = True):
        self.schema_path = Path(schema_path)
        self.schema = self._load_schema()
        self.definitions: dict[str, ParsedSchemaClass] = {}
        self.subjects: dict[str, ParsedSchemaClass | type] = {}
        self.subject_descriptors: dict[str, dict] = {}
        self.subject_routing: dict[str, str] = {}
        self.relative_relevant_json_schemas: dict[Any, dict[str, dict]] = {}
        self.example_jsons: dict[Any, Any] = {}
        self.include_descriptions = include_descriptions
        self._parse_definitions()
        self._parse_subjects()

    @property
    def defaults(self) -> dict[str, dict]:
        """Get all defaults from all parsed definitions."""
        return {name: defn.defaults for name, defn in self.definitions.items()}

    def _load_schema(self) -> dict:
        """Load the JSON schema file."""
        try:
            with open(self.schema_path, "r", encoding="utf-8") as f:
                return jsonc.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Schema file not found: {self.schema_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Error decoding JSON schema file: {e}")

    def _parse_type_string(self, type_str: str):
        """Parse a type string (e.g., 'list[string]', 'dict[string, CharacterStatus]')"""
        type_str = type_str.strip()

        # Basic types
        if type_str in TYPE_MAP:
            return TYPE_MAP[type_str]

        # List types
        list_match = re.match(r"list\[(.+)\]", type_str)
        if list_match:
            inner_type_str = list_match.group(1).strip()
            inner_type = self._parse_type_string(inner_type_str)
            return list[inner_type]

        # dict types
        dict_match = re.match(r"dict\[(.+),\s*(.+)\]", type_str)
        if dict_match:
            key_type_str = dict_match.group(1).strip()
            value_type_str = dict_match.group(2).strip()
            key_type = self._parse_type_string(key_type_str)
            value_type = self._parse_type_string(value_type_str)
            return dict[key_type, value_type]

        # Custom defined types (references to other definitions)
        if type_str in self.definitions:
            return self.definitions[type_str]  # ParsedSchemaClass

        # If it's a definition we haven't parsed yet, return the name as a string placeholder
        if type_str in self.schema.get("definitions", {}):
            return type_str  # Placeholder, will be resolved later

        raise ValueError(f"Unknown type string: {type_str}")

    def _resolve_type_placeholders(self, type_hint: ParsedSchemaClass | type):
        """Recursively resolve string placeholders in type hints."""
        if isinstance(type_hint, str) and type_hint in self.definitions:
            return self.definitions[type_hint]
        elif hasattr(type_hint, "__origin__") and hasattr(type_hint, "__args__"):
            # Handle generics like List, dict
            origin = type_hint.__origin__
            args = tuple(self._resolve_type_placeholders(arg) for arg in type_hint.__args__)
            if origin is list:
                return list[args[0]]
            if origin is dict:
                return dict[args[0], args[1]]
        return type_hint

    def _parse_definitions(self):
        """Parse the 'definitions' section of the schema."""
        schema_definitions = self.schema.get("definitions", {})

        # First pass: Create ParsedSchemaClass objects with string placeholders for types
        for name, definition in schema_definitions.items():
            def_type = definition.get("type")
            if not def_type:
                raise ValueError(f"Definition '{name}' is missing the 'type' attribute.")
            defaults = definition.get("defaults", {})
            triggers_data = definition.get("triggers", {})

            # String: "query_branch_for_changes" -> (Action.QUERY_BRANCH_FOR_CHANGES, None)
            # Dict: {"action": "query_branch_for_changes", "prompt_template": "..."}
            #       -> (Action.QUERY_BRANCH_FOR_CHANGES, {"prompt_template": "..."})
            parsed_triggers = {}
            for trigger_key, actions in triggers_data.items():
                trigger_enum = getattr(Trigger, trigger_key.upper(), trigger_key)  # schema-derived dynamic trigger (e.g. "on_chapter_archived")
                action_list = []
                for action_entry in actions:
                    if isinstance(action_entry, str):
                        action_list.append((getattr(Action, action_entry.upper()), None))
                    elif isinstance(action_entry, dict):
                        action_name = action_entry.get("action")
                        if not action_name:
                            raise ValueError(f"Trigger action dict missing 'action' key: {action_entry}")
                        action = getattr(Action, action_name.upper())
                        override_config = { k: v for k, v in action_entry.items() if k != "action" }
                        action_list.append((action, override_config))
                parsed_triggers[trigger_enum] = action_list
            triggers = parsed_triggers

            if def_type == "dataclass":
                fields_data = definition.get("fields", {})
                if not fields_data:
                    pass  # Allow empty dataclasses

                fields = []
                for field_name, type_str in fields_data.items():
                    fields.append(ParsedSchemaField(field_name, type_str))  # type_str is placeholder
                self.definitions[name] = ParsedSchemaClass(
                    name, definition_type="dataclass", parser=self, fields=fields, defaults=defaults, triggers=triggers
                )
            elif def_type == "alias":
                field_type_str = definition.get("field")
                if not field_type_str:
                    raise ValueError(f"Definition '{name}' of type 'alias' is missing the 'field' attribute.")
                self.definitions[name] = ParsedSchemaClass(
                    name,
                    definition_type="alias",
                    parser=self,
                    field=ParsedSchemaField(name, field_type_str),
                    defaults=defaults,
                    triggers=triggers,
                )
            # Add handling for other types if needed (e.g., enums)

        # Second pass: Resolve type placeholders
        for name, parsed_class_obj in self.definitions.items():
            if parsed_class_obj.definition_type == "dataclass":
                for field_obj in parsed_class_obj.get_fields():
                    if isinstance(field_obj._type, str):
                        field_obj.type = self._parse_type_string(field_obj._type)
                        field_obj.type = self._resolve_type_placeholders(field_obj.type)
                    # Propagate no_update from type to field
                    if isinstance(field_obj.type, ParsedSchemaClass):
                        field_obj.no_update = field_obj.type.no_update
            elif parsed_class_obj.definition_type == "alias":
                field_obj = parsed_class_obj._field
                if isinstance(field_obj._type, str):
                    field_obj.type = self._parse_type_string(field_obj._type)
                    field_obj.type = self._resolve_type_placeholders(field_obj.type)
                if isinstance(field_obj.type, ParsedSchemaClass):
                    field_obj.no_update = field_obj.type.no_update

    def get_definitions_as_json_schema(self) -> dict:
        """Convert all parsed definitions into a JSON schema 'definitions' block."""
        json_schema_definitions = {}
        for name, parsed_class_obj in self.definitions.items():
            json_schema_definitions[name] = parsed_class_obj.to_json_schema_dict(self.definitions)
        return json_schema_definitions

    def get_full_schema_str(self) -> str:
        """Build the full merged JSON schema for all subjects, underscore keys stripped.

        Used as a stable prefix-cache anchor in the system context when
        config['embed_full_schema'] is enabled.
        """
        all_defs = {}
        for name, cls in self.subjects.items():
            schema = self.get_relevant_json_schema_definitions(cls)
            if "definitions" in schema:
                all_defs.update(schema["definitions"])
        return json.dumps(strip_underscore_keys({"definitions": all_defs}), indent=2)

    def get_enum_constraints(self, root_schema_or_type: ParsedSchemaClass | type | str) -> list[tuple[str, list[str]]]:
        """Collect enum constraints for the given target schema.

        Walks the resolved JSON schema and returns a list of
        ``(path, options)`` tuples for every field carrying an ``enum``
        constraint. Example::

            [("importance.faction", ["positive", "negative", "neutral"]),
             ("knows.*", ["knows", "believes", "suspects", "spreading", "sees_through"])]

        Returns an empty list if no enum constraints are found.
        """
        schema = self.get_relevant_json_schema_definitions(root_schema_or_type)
        definitions = schema.get("definitions", {})

        main = schema.get("main_schema", {})
        if "$ref" in main:
            root_name = main["$ref"].split("/")[-1]
        else:
            root_name = None

        constraints: list[tuple[str, list[str]]] = []

        def walk(schema_part: dict, path: str):
            if not isinstance(schema_part, dict):
                return
            if "enum" in schema_part:
                constraints.append((path, schema_part["enum"]))
                return
            if "$ref" in schema_part:
                ref_name = schema_part["$ref"].split("/")[-1]
                if ref_name in definitions:
                    walk(definitions[ref_name], path)
                return
            if "properties" in schema_part:
                for prop_name, prop_schema in schema_part["properties"].items():
                    new_path = f"{path}.{prop_name}" if path else prop_name
                    walk(prop_schema, new_path)
            if "additionalProperties" in schema_part:
                new_path = f"{path}.*" if path else ".*"
                walk(schema_part["additionalProperties"], new_path)
            if "items" in schema_part:
                walk(schema_part["items"], path)

        if root_name and root_name in definitions:
            walk(definitions[root_name], "")
        elif not root_name:
            walk(main, "")

        return constraints

    def get_field_path_forms(
        self, root_schema_or_type: ParsedSchemaClass | type | str, max_depth: int = 3
    ) -> list[tuple[str, str, str]]:
        """Declared path form for every container and object field of the target schema.

        Walks the resolved JSON schema the same way `get_enum_constraints` does and
        returns `(path, kind, form)` per container/object field, where `kind` is one of
        `list`, `map`, `object` and `form` is the literal shape to write::

            [("traits", "map", "traits.<key>"),
             ("relationships", "map", "relationships.<key>"),
             ("relationships.<key>", "list", "relationships.<key>.0 … relationships.<key>.- (append)"),
             ("relationships.<key>.<index>", "object", ".relation, .status, .importance"),
             ("milestones", "list", "milestones.0 … milestones.- (append)")]

        Scalar fields are omitted: they take the bare field name. A map key is a name
        (`<key>`), a list index is an integer (`<index>`), and only a list accepts `-` —
        the prompt-side twin of the Layer 2 container guard.
        """
        schema = self.get_relevant_json_schema_definitions(root_schema_or_type)
        definitions = schema.get("definitions", {})

        main = schema.get("main_schema", {})
        if "$ref" in main:
            root_name = main["$ref"].split("/")[-1]
        else:
            root_name = None

        forms: list[tuple[str, str, str]] = []

        def classify(node: dict) -> str:
            if "properties" in node:
                return "object"
            if "additionalProperties" in node:
                return "map"
            if node.get("type") == "array" or "items" in node:
                return "list"
            return "scalar"

        def walk(node: Any, path: str, depth: int, seen: frozenset):
            if not isinstance(node, dict) or depth > max_depth:
                return
            if "$ref" in node:
                ref_name = node["$ref"].split("/")[-1]
                if ref_name in seen or ref_name not in definitions:
                    return
                walk(definitions[ref_name], path, depth, seen | {ref_name})
                return
            kind = classify(node)
            if kind == "scalar":
                return
            if path:
                if kind == "list":
                    form = f"{path}.0 … {path}.- (append)"
                elif kind == "map":
                    form = f"{path}.<key>"
                else:
                    form = ", ".join(
                        f".{name}" for name in node["properties"] if not str(name).startswith("_")
                    )
                forms.append((path, kind, form))
            if kind == "object":
                for prop_name, prop_schema in node["properties"].items():
                    if str(prop_name).startswith("_"):
                        continue
                    walk(prop_schema, f"{path}.{prop_name}" if path else prop_name, depth + 1, seen)
            elif kind == "map":
                walk(node["additionalProperties"], f"{path}.<key>" if path else "<key>", depth + 1, seen)
            elif kind == "list":
                walk(node.get("items"), f"{path}.<index>" if path else "<index>", depth + 1, seen)

        if root_name and root_name in definitions:
            walk(definitions[root_name], "", 0, frozenset({root_name}))
        elif not root_name:
            walk(main, "", 0, frozenset())

        return forms

    def _collect_refs_from_schema_part(
        self, schema_part: Any, queue: list[str], visited: set[str], all_definition_keys: set[str]
    ):
        """
        Recursively scans a part of a JSON schema, identifies $ref links,
        and adds the referenced definition names to the queue if they are valid and not yet visited.
        """
        if isinstance(schema_part, dict):
            for key, value in schema_part.items():
                if key == "$ref" and isinstance(value, str):
                    # Extract name from "#/definitions/Name"
                    try:
                        ref_name = value.split("/")[-1]
                        if ref_name in all_definition_keys and ref_name not in visited and ref_name not in queue:
                            queue.append(ref_name)
                    except IndexError:
                        # Handle potential malformed $ref, though unlikely with internal generation
                        log.error(f"{_ERROR}Warning: Malformed $ref encountered: {value}{_RESET}")
                else:
                    self._collect_refs_from_schema_part(value, queue, visited, all_definition_keys)
        elif isinstance(schema_part, list):
            for item in schema_part:
                self._collect_refs_from_schema_part(item, queue, visited, all_definition_keys)

    def _type_hint_to_json_schema(self, type_hint: Any, root_schema_obj: ParsedSchemaClass | None = None) -> dict:
        """Converts a Python type hint to a JSON schema dictionary within the SchemaParser context."""
        schema: dict[str, Any] = {}
        if root_schema_obj and root_schema_obj.definition_type == "alias":
            description = root_schema_obj.defaults.get("field_placeholder")
            if description:
                schema["description"] = description

        if isinstance(type_hint, ParsedSchemaClass):
            schema["$ref"] = f"#/definitions/{type_hint.name}"
            return schema

        origin = getattr(type_hint, "__origin__", None)
        args = getattr(type_hint, "__args__", tuple())

        if origin is dict:
            value_schema = self._type_hint_to_json_schema(args[1]) if len(args) > 1 else {}
            schema["type"] = "object"
            schema["additionalProperties"] = value_schema
        elif origin is list:
            item_schema = self._type_hint_to_json_schema(args[0]) if args else {}
            schema["type"] = "array"
            schema["items"] = item_schema
        elif origin is Union:
            schema["anyOf"] = [self._type_hint_to_json_schema(arg) for arg in args]
        elif type_hint is str:
            schema["type"] = "string"
        elif type_hint is int:
            schema["type"] = "integer"
        elif type_hint is float:
            schema["type"] = "number"
        elif type_hint is bool:
            schema["type"] = "boolean"
        elif type_hint is Any:
            pass  # No type to specify
        else:
            schema["type"] = "string"  # Fallback

        return schema
    
    def get_subject_classes(self) -> dict[str, type | ParsedSchemaClass]:
        return self.subjects

    def _strip_descriptions(self, schema: dict) -> dict:
        """Recursively remove 'description' keys from a JSON schema dict."""
        if not isinstance(schema, dict):
            return schema
        if "description" in schema:
            del schema["description"]
        # properties: map of field-name -> field-schema
        if "properties" in schema:
            props = schema["properties"]
            if isinstance(props, dict):
                for prop in props.values():
                    self._strip_descriptions(prop)
        # definitions: map of name -> schema
        if "definitions" in schema:
            defs = schema["definitions"]
            if isinstance(defs, dict):
                for d in defs.values():
                    self._strip_descriptions(d)
        # items: single schema
        if "items" in schema and isinstance(schema["items"], dict):
            self._strip_descriptions(schema["items"])
        # additionalProperties: single schema
        if "additionalProperties" in schema and isinstance(schema["additionalProperties"], dict):
            self._strip_descriptions(schema["additionalProperties"])
        # anyOf/oneOf/allOf: list of schemas
        for key in ("anyOf", "oneOf", "allOf"):
            if key in schema:
                for item in schema[key]:
                    self._strip_descriptions(item)
        return schema

    def get_relevant_json_schema_definitions(self, root_schema_or_type_hint: ParsedSchemaClass | type | str) -> dict:
        """
        Generates a JSON schema for the given root type (which can be a class name,
        a ParsedSchemaClass, or a generic type hint) and includes all recursively
        referenced definitions.
        """
        relevant_json_schemas = self.relative_relevant_json_schemas.get(root_schema_or_type_hint)
        if relevant_json_schemas:
            return relevant_json_schemas

        main_schema: dict = {}
        relevant_definitions: dict[str, dict] = {}
        queue: list[str] = []
        visited: set[str] = set()
        all_definition_keys = set(self.definitions.keys())

        log.info(f"{_HILITE}Collecting relevant definitions for root '{root_schema_or_type_hint}'...{_RESET}")

        # Convert the root type into a preliminary JSON schema and find initial refs.
        if isinstance(root_schema_or_type_hint, str) and root_schema_or_type_hint in self.definitions:
            main_schema = {"$ref": f"#/definitions/{root_schema_or_type_hint}"}
            queue.append(root_schema_or_type_hint)
        elif isinstance(root_schema_or_type_hint, ParsedSchemaClass):
            main_schema = {"$ref": f"#/definitions/{root_schema_or_type_hint.name}"}
            if root_schema_or_type_hint.name in self.definitions:
                queue.append(root_schema_or_type_hint.name)
        else:  # Handle generic types like dict[str, MyClass]
            root_schema_obj = (
                self.definitions.get(root_schema_or_type_hint.name)
                if isinstance(root_schema_or_type_hint, ParsedSchemaClass)
                else None
            )  # Contradictory, whoops
            main_schema = self._type_hint_to_json_schema(root_schema_or_type_hint, root_schema_obj)
            # Find initial references from the generated main schema
            self._collect_refs_from_schema_part(main_schema, queue, visited, all_definition_keys)
            # We reset visited here because we only used it to de-duplicate the initial queue.
            visited = set()

        # Process the queue to find all nested definitions.
        while queue:
            current_name = queue.pop(0)
            if current_name in visited:
                continue
            visited.add(current_name)

            parsed_class_obj = self.definitions.get(current_name)
            if not parsed_class_obj:
                log.info(f"{_ERROR}Warning: Definition '{current_name}' not found during recursive collection.{_RESET}")
                continue

            current_schema_json = parsed_class_obj.to_json_schema_dict(self.definitions)
            relevant_definitions[current_name] = current_schema_json

            # Scan the generated schema for more references to add to the queue.
            self._collect_refs_from_schema_part(current_schema_json, queue, visited, all_definition_keys)

        # No definitions needed
        if self._is_primitive_schema(main_schema):
            primitive_description = self._get_primitive_type_description(main_schema)
            if not self.include_descriptions:
                self._strip_descriptions(primitive_description)
            json_schema = {"main_schema": primitive_description, "definitions": {}}
            if self.include_descriptions:
                self.relative_relevant_json_schemas[root_schema_or_type_hint] = json_schema
            return json_schema

        if not self.include_descriptions:
            self._strip_descriptions(main_schema)
            for d in relevant_definitions.values():
                self._strip_descriptions(d)
            return {"main_schema": main_schema, "definitions": relevant_definitions}

        json_schema = {"main_schema": main_schema, "definitions": relevant_definitions}
        self.relative_relevant_json_schemas[root_schema_or_type_hint] = json_schema
        return json_schema

    def _is_primitive_schema(self, main_schema: dict) -> bool:
        """
        Check if the main schema represents a primitive type that doesn't need complex JSON schema.
        Returns True for simple types like string, integer, number, boolean, or array of primitives.
        """
        if not isinstance(main_schema, dict):
            return True

        # Single primitive type
        if "type" in main_schema and main_schema["type"] in ("string", "integer", "number", "boolean", "null"):
            return True

        # Array of primitives (e.g., {"type": "array", "items": {"type": "string"}})
        if main_schema.get("type") == "array":
            items_type = main_schema.get("items", {})
            if isinstance(items_type, dict) and items_type.get("type") in ("string", "integer", "number", "boolean", "null"):
                return True
            if isinstance(items_type, dict) and "enum" in items_type:
                return True

        # Plain object (dict) without references - consider primitive-like for simplicity
        if main_schema.get("type") == "object" and not main_schema.get("$ref"):
            properties = main_schema.get("properties", {})
            additional_properties = main_schema.get("additionalProperties")
            # Only treat as primitive if no properties AND no meaningful additionalProperties
            if not properties and not (additional_properties and isinstance(additional_properties, dict)):
                return True

        return False

    def _get_primitive_type_description(self, main_schema: dict) -> dict:
        """
        Generate a simplified description for primitive types.
        Returns a dict with a friendly description instead of complex JSON schema.
        """
        schema_type = main_schema.get("type", "unknown")

        description = ""
        if schema_type == "string":
            description = "A plain text string value"
        elif schema_type == "integer":
            description = "An integer number"
        elif schema_type == "number":
            description = "A number (integer or decimal)"
        elif schema_type == "boolean":
            description = "A true/false value"
        elif schema_type == "null":
            description = "A null value"
        elif schema_type == "object":
            properties = main_schema.get("properties", {})
            if properties:
                # Has properties, not a primitive - shouldn't happen with _is_primitive_schema returning True
                description = "An object with fields"
            else:
                description = "A simple key-value map (dictionary without defined fields)"
        elif main_schema.get("type") == "array":
            items = main_schema.get("items", {})
            item_type = items.get("type", "unknown") if isinstance(items, dict) else "unknown"
            if item_type == "string":
                description = "A list of text strings"
            elif item_type == "integer":
                description = "A list of integers"
            elif item_type == "number":
                description = "A list of numbers"
            else:
                description = "A list of items"
            # Check for enum
            if isinstance(items, dict) and "enum" in items:
                allowed = items["enum"]
                description = f"A list (choose from: {', '.join(str(v) for v in allowed)})"
        else:
            description = "A value"

        return {
            "type": "primitive",
            "description": description,
            "schema": main_schema
        }

    def _parse_subjects(self):
        """Parse the 'subjects' section (descriptor map), resolving types."""
        schema_subjects = self.schema.get("subjects", {})
        self.subject_descriptors: dict[str, dict] = {}
        for name, entry in schema_subjects.items():
            descriptor = dict(entry) if isinstance(entry, dict) else {"struct": entry}
            struct_name = descriptor.get("struct", "")
            parsed_type = self._parse_type_string(struct_name)
            resolved_type = self._resolve_type_placeholders(parsed_type)
            self.subjects[name] = resolved_type
            self.subject_descriptors[name] = descriptor
        self.subject_routing = {
            name: desc["routing"]
            for name, desc in self.subject_descriptors.items()
            if desc.get("routing")
        }

    def generate_example_json(self, type_hint: Any, depth: int = 0, max_depth: int = 8) -> Any:
        """
        Generates an example JSON-like structure for a given type hint, which can be
        a ParsedSchemaClass or a generic type.
        """
        if depth > max_depth:
            return f"<max_depth_reached>"

        example_json = self.example_jsons.get(type_hint)
        if example_json:
            return example_json

        value = None

        if isinstance(type_hint, ParsedSchemaClass):
            new_depth = (depth + 1) if type_hint.definition_type == "dataclass" else depth
            value = type_hint.generate_example_json(self.definitions, new_depth, max_depth)
        else:
            origin = getattr(type_hint, "__origin__", None)
            args = getattr(type_hint, "__args__", tuple())
            log.info(f"origin: {origin}, args: {args}")

            if origin is list and args:
                item_example = self.generate_example_json(args[0], depth + 1, max_depth)
                value = [item_example]
            elif origin is dict and len(args) == 2:
                key_example = "key_example"  # Simplified key example for generics
                value_example = self.generate_example_json(args[1], depth + 1, max_depth)
                value = {key_example: value_example}
            elif type_hint is str:
                value = "string_example"
            elif type_hint is int:
                value = 0
            elif type_hint is float:
                value = 0.0
            elif type_hint is bool:
                value = True
            elif type_hint is Any:
                value = "any_value"
            else:
                value = f"<unknown_type_{str(type_hint)}>"

        self.example_jsons[type_hint] = value
        return value

    def generate_example_json_comments(self, type_hint: Any, depth: int = 0, max_depth: int = 8) -> dict | None:
        """Build a jsonc comments tree for a type hint, parallel to generate_example_json."""
        if depth > max_depth:
            return None
        if isinstance(type_hint, ParsedSchemaClass):
            return type_hint.generate_example_comments(self.definitions, depth, max_depth)
        return None

    def get_subject_class(self, subject_name: str) -> ParsedSchemaClass | None:
        """Get the parsed class definition for a top-level subject."""
        subject_type = self.subjects.get(subject_name)
        if isinstance(subject_type, ParsedSchemaClass):
            return subject_type
        if hasattr(subject_type, "__origin__"):
            args = getattr(subject_type, "__args__", tuple())
            if subject_type.__origin__ is dict and isinstance(args[1], ParsedSchemaClass):
                return args[1]
            elif subject_type.__origin__ is list and isinstance(args[0], ParsedSchemaClass):
                return args[0]
        return None

    def validate_data(self, data_instance: Any, schema_name: str, path: str = "") -> list[str]:
        """
        Recursively validates the data_instance against the schema definition.
        Returns a list of human-readable error messages.
        """
        errors: list[str] = []
        schema_definition = self.definitions.get(schema_name)

        if not schema_definition:
            errors.append(f"Schema definition for '{schema_name}' not found at path '{path}'.")
            return errors

        current_path = path if path else schema_name

        if schema_definition.definition_type == "dataclass":
            if not isinstance(data_instance, dict):
                errors.append(f"Invalid type at '{current_path}': Expected a dictionary, got {type(data_instance).__name__}.")
                return errors

            # Check for required fields
            for field_def in schema_definition.get_fields():
                if field_def.name.startswith("_"):  # Skip internal fields (auto-set)
                    continue
                if field_def.default is None and field_def.name not in data_instance:
                    errors.append(f"Missing required field '{field_def.name}' at '{current_path}'.")

            # Check types of existing fields
            for key, value in data_instance.items():
                field_def = schema_definition.get_field(key)
                field_path = f"{current_path}.{key}"
                if not field_def:
                    errors.append(f"Unexpected field '{key}' found at '{current_path}'.")
                    continue

                expected_type = field_def.type
                errors.extend(self._validate_value_type(value, expected_type, field_path))

        elif schema_definition.definition_type == "alias":
            expected_type = schema_definition.get_field().type
            errors.extend(self._validate_value_type(data_instance, expected_type, current_path))

        else:
            errors.append(
                f"Unknown schema definition type '{schema_definition.definition_type}' for '{schema_name}' at '{current_path}'."
            )

        return errors

    def _validate_value_type(self, value: Any, expected_type: Any, current_path: str) -> list[str]:
        """Helper function to validate the type of a single value."""
        errors: list[str] = []

        if expected_type is Any:
            return errors

        origin_type = get_origin(expected_type)
        args_type = get_args(expected_type)

        if isinstance(expected_type, ParsedSchemaClass):
            # Recursively validate against the nested schema definition
            errors.extend(self.validate_data(value, expected_type.name, path=current_path))
        elif origin_type is list:
            if not isinstance(value, list):
                errors.append(f"Invalid type at '{current_path}': Expected a list, got {type(value).__name__}.")
                return errors
            if args_type:
                item_type = args_type[0]
                for i, item in enumerate(value):
                    item_path = f"{current_path}[{i}]"
                    errors.extend(self._validate_value_type(item, item_type, item_path))
        elif origin_type is dict:
            if not isinstance(value, dict):
                errors.append(f"Invalid type at '{current_path}': Expected a dictionary, got {type(value).__name__}.")
                return errors
            if args_type and len(args_type) == 2:
                key_type, val_type = args_type
                for k, v in value.items():
                    # Validate key type (usually str for JSON, but schema might specify)
                    if not isinstance(k, key_type):
                        errors.append(
                            f"Invalid key type at '{current_path}': Expected {key_type.__name__} for key, got {type(k).__name__} ('{k}')."
                        )
                    val_path = f"{current_path}['{k}']"
                    errors.extend(self._validate_value_type(v, val_type, val_path))
        elif expected_type in TYPE_MAP.values():
            if not isinstance(value, expected_type):
                if isinstance(value, str) and (expected_type is bool or expected_type is float or expected_type is int):
                    errors.append(
                        f"Invalid type at '{current_path}': Expected {expected_type.__name__}, got {type(value).__name__} ('{value}')."
                    )
        else:
            if not isinstance(value, expected_type):
                errors.append(
                    f"Type mismatch at '{current_path}': Expected type compatible with '{expected_type}', got {type(value).__name__} ('{value}')."
                )

        return errors


# Example usage (for testing)
if __name__ == "__main__":
    try:
        schema_file_path = Path(__file__).parent / "subjects_schema.json"
        if not schema_file_path.exists():
            from ..runtime import runtime
            schema_file_path = runtime.extension_dir / "user_data" / "example" / "subjects_schema.json"

        parser = SchemaParser(schema_file_path)
        log.info("Schema loaded and parsed successfully.")

        log.info("\n" + "=" * 60)
        log.info("JSON SCHEMA FOR ALL SUBJECTS")
        log.info("=" * 60)
        
        all_subjects_schema = {}
        for subject_name, subject_type in parser.subjects.items():
            log.info(f"\n--- JSON Schema for: {subject_name} ---")
            
            subject_class = parser.get_subject_class(subject_name)
            if subject_class:
                schema_def = parser.get_relevant_json_schema_definitions(subject_class)
                all_subjects_schema[subject_name] = schema_def
                log.info(json.dumps(schema_def, indent=2))
            else:
                log.info(f"Could not get subject class for '{subject_name}': {subject_type}")

        log.info("\n" + "=" * 60)
        log.info("COMBINED FULL SCHEMA")
        log.info("=" * 60)
        combined_schema = {"subjects": all_subjects_schema, "definitions": parser.get_definitions_as_json_schema()}
        log.info(json.dumps(combined_schema, indent=2))

        log.info("\n" + "=" * 60)
        log.info("DEFINITIONS")
        log.info("=" * 60)
        for name, definition_obj in parser.definitions.items():
            log.info(f"- {name} (type: {definition_obj.definition_type}):")
            if definition_obj.definition_type == "dataclass":
                for field in definition_obj.get_fields():
                    log.info(f"  - {field.name}: {field.type} (default: {field.default})")
            elif definition_obj.definition_type == "alias":
                log.info(f"  - Field Type: {definition_obj._field}")
            if definition_obj.defaults:
                log.info(f"  - Defaults: {definition_obj.defaults}")

    except (FileNotFoundError, ValueError) as e:
        log.info(f"Error: {e}")


class SchemaWrapper:
    """Wrapper for schema that provides dynamic field access and introspection."""

    def __init__(self, schema_classes: dict[str, ParsedSchemaClass]):
        self.schema_classes = schema_classes

    def get_field_info(self, entity_type: str, field_name: str) -> dict | None:
        """Get metadata for a field including type, default, and relationship config.

        Args:
            entity_type: Entity type name (e.g., "Character", "Group")
            field_name: Field name (e.g., "milestones", "relationships")

        Returns:
            Dict with keys: type, default, placeholder, relationship_config, or None if not found
        """
        schema_class = self.schema_classes.get(entity_type)
        if not schema_class:
            return None

        if schema_class.definition_type == "dataclass":
            field = schema_class.get_field(field_name)
            if field:
                return {
                    "type": field.type,
                    "name": field.name,
                    "default": field.default,
                }

        defaults = schema_class.defaults or {}
        placeholder_key = f"{field_name}_placeholder"
        return {
            "type": None,
            "default": defaults.get(field_name),
            "placeholder": defaults.get(placeholder_key),
            "relationship_config": defaults.get("relationship_format", {}).get(field_name),
        }

    def get_all_data_fields(self, entity_type: str) -> list[str]:
        """Get all data field names for an entity type (excluding placeholder keys).

        Args:
            entity_type: Entity type name (e.g., "Character", "Group")

        Returns:
            List of field names that hold data (not placeholder descriptions)
        """
        schema_class = self.schema_classes.get(entity_type)
        if not schema_class:
            return []

        if schema_class.definition_type == "dataclass":
            return [f.name for f in schema_class.get_fields()]

        return []

    def get_relationship_fields(self, entity_type: str) -> dict[str, dict]:
        """Get all relationship field configurations for an entity type.

        Args:
            entity_type: Entity type name (e.g., "Character", "Group")

        Returns:
            Dict mapping field names to relationship config dicts
        """
        schema_class = self.schema_classes.get(entity_type)
        if not schema_class:
            return {}

        return schema_class.get_relationship_fields()

    def resolve_field_type(self, entity_type: str, field_name: str) -> type | ParsedSchemaClass | None:
        """Resolve the actual type for a field, following aliases.

        Args:
            entity_type: Entity type name
            field_name: Field name

        Returns:
            Resolved type (primitive type, ParsedSchemaClass, or None)
        """
        schema_class = self.schema_classes.get(entity_type)
        if not schema_class:
            return None

        if schema_class.definition_type == "dataclass":
            field = schema_class.get_field(field_name)
            if field:
                return self._resolve_type_recursive(field.type)

        return None

    def _resolve_type_recursive(self, t: type | ParsedSchemaClass) -> type | ParsedSchemaClass:
        """Recursively resolve type through aliases."""
        if isinstance(t, ParsedSchemaClass) and t.definition_type == "alias":
            if t._field:
                return self._resolve_type_recursive(t._field.type)
        return t

    def get_filterable_fields(self, entity_type: str) -> list[str]:
        """Get fields that can be used for filtering based on schema defaults.

        Args:
            entity_type: Entity type name

        Returns:
            List of field names that have importance or scene metadata
        """
        schema_class = self.schema_classes.get(entity_type)
        if not schema_class:
            return []

        filterable = []
        defaults = schema_class.defaults or {}

        for key, value in defaults.items():
            if key.endswith("_placeholder"):
                continue
            if key in ["importance", "score", "faction"]:
                continue
            if isinstance(value, dict):
                if "importance" in value or "scenes" in value:
                    filterable.append(key)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict) and ("importance" in item or "scenes" in item):
                        if key not in filterable:
                            filterable.append(key)
                        break

        return filterable

    def get_field_value(self, entity_data: dict, entity_type: str, field_name: str, default=None):
        """Get a field value from entity data using schema-defined field names.

        Supports fallback: tries exact field name first, then common variations.

        Args:
            entity_data: The entity's data dict (e.g., character entry)
            entity_type: Entity type name (e.g., "Character")
            field_name: Field name to get
            default: Default value if not found

        Returns:
            Field value or default
        """
        if field_name in entity_data:
            return entity_data[field_name]

        schema_class = self.schema_classes.get(entity_type)
        if not schema_class:
            return default

        defaults = schema_class.defaults or {}
        placeholder_key = f"{field_name}_placeholder"
        if placeholder_key in defaults:
            return entity_data.get(field_name, default)

        return default

    def get_nested_field_value(self, entity_data: dict, entity_type: str, path: str, default=None):
        """Get a nested field value using dot notation (e.g., "relationships.Bob.0.status").

        Args:
            entity_data: The entity's data dict
            entity_type: Entity type name
            path: Dot-separated path (e.g., "group_status.Rebel Force.position")
            default: Default value if not found

        Returns:
            Value at path or default
        """
        parts = split_keys_to_list(path)
        current = entity_data

        for i, part in enumerate(parts):
            if isinstance(current, dict):
                if part.isdigit():
                    if part in current:
                        current = current[part]
                    else:
                        idx = int(part)
                        if isinstance(current, list) and idx < len(current):
                            current = current[idx]
                        else:
                            return default
                else:
                    if part in current:
                        current = current[part]
                    else:
                        current = self.get_field_value(current, entity_type, part)
                    if current is None:
                        return default
            elif isinstance(current, list):
                if part.isdigit():
                    idx = int(part)
                    if idx < len(current):
                        current = current[idx]
                    else:
                        return default
                else:
                    return default
            else:
                return default

        return current if current is not None else default

    def get_entity_fields(self, entity_type: str) -> dict[str, dict]:
        """Get all fields for an entity type with their metadata.

        Returns:
            Dict mapping field names to field metadata (type, relationship_config, etc.)
        """
        schema_class = self.schema_classes.get(entity_type)
        if not schema_class:
            return {}

        result = {}
        if schema_class.definition_type == "dataclass":
            for field in schema_class.get_fields():
                result[field.name] = {
                    "type": field.type,
                    "default": field.default,
                }

        defaults = schema_class.defaults or {}
        relationship_map = defaults.get("relationship_format", {})
        for key, value in defaults.items():
            if key.endswith("_placeholder"):
                continue
            if key not in result:
                result[key] = {"default": value}

            if key in relationship_map:
                result[key]["relationship_config"] = relationship_map[key]

        return result

    def get_importance_field_path(self, entity_type: str, field_name: str) -> str:
        """Get the path to the importance score for a field (e.g., "importance.score").

        Args:
            entity_type: Entity type name
            field_name: Field name (e.g., "milestones", "group_status")

        Returns:
            Dot-separated path to importance (e.g., "importance.score")
        """
        return f"{field_name}.importance.score"

    def get_entity_types(self) -> list[str]:
        """Get all available entity type names from the schema.

        Returns:
            List of entity type names (e.g., ["Character", "Group", "Event"])
        """
        return list(self.schema_classes.keys())

    def get_relationship_targets(self, entity_type: str, field_name: str) -> dict[str, Any] | None:
        """Get the target entity type and configuration for a relationship field.

        Args:
            entity_type: Entity type name (e.g., "Character")
            field_name: Field name (e.g., "relationships", "group_status")

        Returns:
            Dict with keys: target_type, target_class, bidirectional, or None if not a relationship field
        """
        schema_class = self.schema_classes.get(entity_type)
        if not schema_class:
            return None

        relationship_format = schema_class.get_relationship_fields()
        rel_config = relationship_format.get(field_name)

        if not rel_config:
            return None

        return {
            "target_type": rel_config.get("target_type"),
            "target_class": rel_config.get("relationship_definition"),
            "bidirectional": rel_config.get("bidirectional", False),
            "config": rel_config,
        }

    def get_importance(self, entity_data: dict, entity_type: str, field_name: str, default: int = 0) -> int:
        """Get the importance score for an item within a field.

        Args:
            entity_data: The entity's data dict
            entity_type: Entity type name
            field_name: Field name containing the item (e.g., "milestones", "relationships")
            default: Default importance if not found

        Returns:
            Importance score as integer
        """
        entity_field = entity_data.get(field_name)
        if not entity_field:
            return default

        if isinstance(entity_field, list):
            if len(entity_field) > 0:
                first_item = entity_field[0]
                if isinstance(first_item, dict):
                    importance = first_item.get("importance")
                    if isinstance(importance, dict):
                        return importance.get("score", default)
                    elif isinstance(importance, int):
                        return importance
            return default

        if isinstance(entity_field, dict):
            importance = entity_field.get("importance")
            if isinstance(importance, dict):
                return importance.get("score", default)
            elif isinstance(importance, int):
                return importance

        return default