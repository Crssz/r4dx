// tests/server/test_q4moe_template.cpp -- verifies that Qwen/Qwen4-35B-A3B's chat_template.jinja
// (including `| sort(attribute='position')` for tool-response ordering, `reasoning_effort`, thinking
// on/off, and multi-turn `reasoning_content`) parses and renders cleanly through r4dx::ChatTemplate
// + minja. CPU only, self-contained (never skips).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "chat_template.h"
#include "dialect.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

bool EndsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

const char* kQwen4MoeChatTemplate = R"jinja({#- Qwen4 Jinja chat template for compatibility only. Deliberate omissions:
    - tool-result ordering is limited to text-only runs with explicit tool_call_id.
      Media runs keep input order: HF collects media before rendering this template.
      Missing/null tool_call_id never falls back to id: newer HF versions strip null
      fields before rendering, so these cases cannot be distinguished here.
      For full Python ordering semantics, reorder messages before media collection.
    - tool_calls[].function.arguments is only read as a dict; other types cause exceptions.
    - no anti-injection: the encoder tokenizes data with allow_special=false, so message
      text can never become a control token. A flat string cannot express that, and
      re-tokenizing it does not reproduce the encoder's token ids -- use the Qwen4
      tokenizer's apply_chat_template(tokenize=True) for exact ids.
    - the generation blocks (return_assistant_tokens_mask) cover a whole assistant
      body; the encoder additionally masks out media placeholders inside it.
-#}
{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('video', 'video_url') -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('audio', 'audio_url') -%}
                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
            {%- else -%}
                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_reasoning(reasoning) -%}
    {%- if reasoning is string -%}
        {{- reasoning -}}
    {%- elif reasoning is iterable and reasoning is not mapping -%}
        {%- for item in reasoning -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') in (none, 'text') -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- else -%}
                {{- item | tojson -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif reasoning is not none -%}
        {{- reasoning | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tools -%}
        {%- if tool is not mapping -%}
            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Expected a function schema dict.') -}}
        {%- elif tool.get('type') == 'function' and 'function' in tool -%}
            {{- tool | tojson -}}
        {%- elif 'function' in tool -%}
            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}
        {%- else -%}
            {{- ({'type': 'function', 'function': tool}) | tojson -}}
        {%- endif -%}
        {{- '\n' -}}
    {%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n' -}}
    {{- '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if tool_call.function is mapping -%}
            {%- set name = tool_call.function.get('name', '') -%}
            {%- set arguments = tool_call.function.get('arguments') -%}
        {%- else -%}
            {%- set name = tool_call.get('name', '') -%}
            {%- set arguments = tool_call.get('arguments') -%}
        {%- endif -%}
        {{- '<tool_call>\n<function=' ~ name ~ '>\n' -}}
        {%- if arguments is mapping -%}
            {%- for arg_name, arg_value in arguments | items -%}
                {{- '<parameter=' ~ (arg_name if arg_name is string else arg_name | tojson) ~ '>\n' -}}
                {{- arg_value if arg_value is string else arg_value | tojson -}}
                {{- '\n</parameter>\n' -}}
            {%- endfor -%}
        {%- elif arguments is not none and (arguments is not string or (arguments | trim) != '')  -%}
            {{- raise_exception('Unexpected argument types. Expected dict.') -}}
        {%- endif -%}
        {{- '</function>\n</tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}
    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n' -}}
    {{- render_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{#- Sort text-only tool-result runs only when every explicit tool_call_id resolves. -#}
{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}
{%- for message in messages + [none] -%}
    {%- if message is none or message.get('role') != 'tool' -%}
        {%- if not order.unresolved -%}
            {%- set order.pending = order.pending | sort(attribute='position') -%}
        {%- endif -%}
        {%- for item in order.pending -%}
            {%- set order.messages = order.messages + [item.message] -%}
        {%- endfor -%}
        {%- set order.pending = [] -%}
        {%- set order.unresolved = false -%}
        {%- if message is not none -%}
            {%- if message.get('role') == 'assistant' -%}
                {%- set order.call_ids = [] -%}
                {%- for call in message.get('tool_calls') or [] -%}
                    {%- if call is mapping and call.get('id') is not none -%}
                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
            {%- set order.messages = order.messages + [message] -%}
        {%- endif -%}
    {%- else -%}
        {#- Do not reorder media independently of the processor's already-collected inputs. -#}
        {%- set content = message.get('content') -%}
        {%- if content is iterable and content is not string and content is not mapping -%}
            {%- for part in content -%}
                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}
                    {%- set order.unresolved = true -%}
                {%- endif -%}
            {%- endfor -%}
        {%- elif content is not none and content is not string -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set cid = message.get('tool_call_id') -%}
        {%- set match = namespace(position=none) -%}
        {%- for call_id in order.call_ids -%}
            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}
                {%- set match.position = loop.index0 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if match.position is none -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = order.messages -%}
{#- with preserve_thinking=false, reasoning survives only on and after the last user turn -#}
{%- set ns = namespace(last_user=-1) -%}
{%- if not preserve_thinking -%}
    {%- for message in messages -%}
        {%- if message.get('role') == 'user' -%}
            {%- set ns.last_user = loop.index0 -%}
        {%- endif -%}
    {%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}
            {%- set reasoning = '' -%}
        {%- elif 'reasoning_content' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}
        {%- elif 'reasoning' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}
        {%- else -%}
            {%- set reasoning = '' -%}
        {%- endif -%}
        {%- set content = render_content(message.get('content')) | trim -%}
        {{- '<|im_start|>assistant\n<think>' -}}
        {#- Keep prefilled tags outside the assistant loss mask. -#}
        {%- if effort == 'off' and not reasoning -%}
            {{- '</think>' -}}
            {%- set think_completion = '' -%}
        {%- else -%}
            {%- set think_completion = reasoning + '</think>' -%}
        {%- endif -%}
        {%- generation -%}
        {{- think_completion + content -}}
        {%- if message.get('tool_calls') -%}
            {{- render_tool_calls(message['tool_calls']) -}}
        {%- endif -%}
        {{- '<|im_end|>' -}}
        {%- endgeneration -%}
        {{- '\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' + render_content(message.get('content')) + '\n<|im_end|>\n' -}}
    {%- else -%}
        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user, assistant and tool.') -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%})jinja";

}  // namespace

int main() {
  r4dx::ChatTemplateOptions opts;
  opts.apply_polyfills = r4dx::server::Qwen4MoeDialect().chat_template_polyfills;
  const r4dx::ChatTemplate tpl = r4dx::ChatTemplate::from_source(kQwen4MoeChatTemplate, "", "<|im_end|>", opts);

  // 1. Efforts + thinking on/off
  const r4dx::ChatJson simple_msgs = r4dx::ChatJson::parse(R"([{"role":"user","content":"Hello"}])");
  for (const char* effort : {"xhigh", "high", "low"}) {
    r4dx::ChatJson extra = {{"enable_thinking", true}, {"reasoning_effort", effort}};
    const std::string out = tpl.render(simple_msgs, true, r4dx::ChatJson::array(), extra);
    CHECK(out.find(std::string("Reasoning effort is set to ") + effort + ".") != std::string::npos);
    CHECK(EndsWith(out, "<|im_start|>assistant\n<think>"));
  }
  {
    r4dx::ChatJson extra = {{"enable_thinking", false}};
    const std::string out = tpl.render(simple_msgs, true, r4dx::ChatJson::array(), extra);
    CHECK(out.find("Reasoning effort is set to off.") != std::string::npos);
    CHECK(EndsWith(out, "<|im_start|>assistant\n<think></think>"));
  }

  // 2. Out-of-order tool responses sorted by tool_call_id position (`| sort(attribute='position')`)
  const r4dx::ChatJson tools = r4dx::ChatJson::parse(R"([
    {"type":"function","function":{"name":"f_a","description":"A","parameters":{"type":"object","properties":{}}}},
    {"type":"function","function":{"name":"f_b","description":"B","parameters":{"type":"object","properties":{}}}}
  ])");
  const r4dx::ChatJson reordered_msgs = r4dx::ChatJson::parse(R"([
    {"role":"user","content":"Run both"},
    {"role":"assistant","content":"","reasoning_content":"Calling A then B.",
     "tool_calls":[
       {"id":"c1","type":"function","function":{"name":"f_a","arguments":{"k":1}}},
       {"id":"c2","type":"function","function":{"name":"f_b","arguments":{"k":2}}}
     ]},
    {"role":"tool","tool_call_id":"c2","content":"RES_B"},
    {"role":"tool","tool_call_id":"c1","content":"RES_A"},
    {"role":"user","content":"Done?"}
  ])");
  {
    r4dx::ChatJson extra = {{"enable_thinking", true}, {"reasoning_effort", "high"}};
    const std::string rendered = tpl.render(reordered_msgs, true, tools, extra);
    const size_t pos_a = rendered.find("RES_A");
    const size_t pos_b = rendered.find("RES_B");
    CHECK(pos_a != std::string::npos && pos_b != std::string::npos && pos_a < pos_b);
    CHECK(rendered.find("<think>Calling A then B.</think>") != std::string::npos);
    CHECK(rendered.find("<tool_call>\n<function=f_a>\n<parameter=k>\n1\n</parameter>\n</function>\n</tool_call>") !=
          std::string::npos);
  }

  // 3. Temp dir with tokenizer-compat/ loading via ChatTemplate::from_directory
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "r4dx_test_q4moe_tmpl_dir";
  fs::remove_all(root);
  fs::create_directories(root / "tokenizer-compat");
  {
    std::ofstream(root / "tokenizer-compat" / "chat_template.jinja", std::ios::binary) << kQwen4MoeChatTemplate;
    std::ofstream(root / "tokenizer-compat" / "tokenizer.json", std::ios::binary) << "{}";
    std::ofstream(root / "tokenizer-compat" / "tokenizer_config.json", std::ios::binary)
        << R"({"eos_token":"<|im_end|>","tokenizer_class":"TokenizersBackend","response_template":{"fields":{"reasoning_content":{"open":"<think>"}}}})";
  }
  const std::string tok_dir = r4dx::server::ResolveTokenizerDir(r4dx::server::Qwen4MoeDialect(), root.string());
  const r4dx::ChatTemplate from_dir = r4dx::ChatTemplate::from_directory(tok_dir, opts);
  CHECK(from_dir.render(simple_msgs, true, r4dx::ChatJson::array(), {{"enable_thinking", false}}) ==
        tpl.render(simple_msgs, true, r4dx::ChatJson::array(), {{"enable_thinking", false}}));
  fs::remove_all(root);

  if (g_failures != 0) {
    std::fprintf(stderr, "test_q4moe_template: %d failure(s)\n", g_failures);
    return 1;
  }
  std::puts("test_q4moe_template: OK");
  return 0;
}
