#include "tool_grammar.hpp"

#include <stdexcept>
#include <utility>

namespace eng {

namespace {
constexpr uint16_t L_OPEN = 0, L_NAME_END = 1, L_PNAME_END = 2, L_NL = 3, L_END = 4;
constexpr size_t kMaxHeaderBuf = 256;

std::string parse_recipient(const std::string &hdr) {
  const size_t p = hdr.find("to=");
  if (p == std::string::npos)
    return "user";
  size_t s = p + 3;
  size_t e = s;
  while (e < hdr.size() && hdr[e] != ' ' && hdr[e] != '\t' && hdr[e] != '\r' && hdr[e] != '\n')
    ++e;
  return (e > s) ? hdr.substr(s, e - s) : std::string("user");
}
} // namespace

void TokenBytes::set(std::vector<std::string> bytes, std::vector<bool> special) {
  if (bytes.size() != special.size())
    throw std::runtime_error("token table: bytes and special differ in length");
  bytes_ = std::move(bytes);
  special_ = std::move(special);
}

ToolGrammar::ToolGrammar(const TokenBytes &vocab, GrammarSpec spec)
    : vocab_(vocab), spec_(std::move(spec)) {
  if (!vocab_.loaded())
    throw std::runtime_error("tool grammar needs the token table");
  const bool atem = (spec_.format == GrammarFormat::Atem);
  if (atem) {
    lits_ = {"<atem:function_calls>\n<atem:invoke name=\"", ">\n", ">", "\n", "\n</atem:function_calls>"};
    altParam_ = "<atem:parameter name=\"";
    altEnd_ = "</atem:invoke>";
    paramClose_ = "</atem:parameter>";
    nameTerm_ = '"';
    if (spec_.startTok >= vocab_.size() || spec_.msgTok >= vocab_.size())
      throw std::runtime_error("tool grammar: token id out of range");
  } else {
    lits_ = {"\n<function=", "\n", "\n", "\n", "\n</tool_call>"};
    altParam_ = "<parameter=";
    altEnd_ = "</function>";
    paramClose_ = "</parameter>";
    nameTerm_ = '>';
    if (spec_.trigger >= vocab_.size() || (spec_.thinkClose && *spec_.thinkClose >= vocab_.size()) ||
        (spec_.thinkOpen && *spec_.thinkOpen >= vocab_.size()))
      throw std::runtime_error("tool grammar: token id out of range");
  }
  if (spec_.tools.empty())
    throw std::runtime_error("tool grammar: no tools");
  const char *badTool = atem ? "\"\n\r<>&" : ">\n";
  const char *badParam = atem ? "\"\n\r<>&" : ">\n";
  for (const auto &t : spec_.tools) {
    if (t.name.empty() || t.name.find_first_of(badTool) != std::string::npos)
      throw std::runtime_error("tool grammar: bad tool name");
    if (t.required.size() != t.params.size())
      throw std::runtime_error("tool grammar: required and params differ in length");
    if (t.params.size() > ToolSpec::kMaxParams)
      throw std::runtime_error("tool grammar: too many parameters");
    for (const auto &p : t.params)
      if (p.empty() || p.find_first_of(badParam) != std::string::npos)
        throw std::runtime_error("tool grammar: bad parameter name");
  }
}

ToolGrammar::State ToolGrammar::start() const {
  State s;
  if (spec_.format == GrammarFormat::Atem)
    s.mode = spec_.inHeader ? Mode::Header : Mode::Free;
  else
    s.mode = spec_.inThink ? Mode::Think : Mode::Free;
  return s;
}

void ToolGrammar::enterLit(State &s, uint16_t lit, Next next) const {
  s.mode = Mode::Lit;
  s.lit = lit;
  s.next = next;
  s.pos = 0;
  s.buf.clear();
}

bool ToolGrammar::requiredDone(const State &s) const {
  const auto &t = spec_.tools[size_t(s.tool)];
  for (size_t i = 0; i < t.params.size(); ++i)
    if (t.required[i] && !(s.used >> i & 1))
      return false;
  return true;
}

bool ToolGrammar::paramLeft(const State &s) const {
  const auto &t = spec_.tools[size_t(s.tool)];
  const size_t n = t.params.size();
  const uint64_t all = n == ToolSpec::kMaxParams ? ~uint64_t(0) : (uint64_t(1) << n) - 1;
  return t.anyParams || s.used != all;
}

static bool startsWith(const std::string &whole, const std::string &prefix) {
  return whole.size() >= prefix.size() && whole.compare(0, prefix.size(), prefix) == 0;
}

bool ToolGrammar::step(State &s, unsigned char c) const {
  switch (s.mode) {
  case Mode::Free:
  case Mode::Think:
  case Mode::Header:
    return true;
  case Mode::Lit: {
    const std::string &lit = lits_[s.lit];
    if (c != static_cast<unsigned char>(lit[s.pos]))
      return false;
    if (++s.pos < lit.size())
      return true;
    switch (s.next) {
    case ToName:
      s.mode = Mode::Name;
      s.buf.clear();
      break;
    case ToAlt:
      s.mode = Mode::Alt;
      s.buf.clear();
      break;
    case ToValue:
      s.mode = Mode::Value;
      s.pos = 0;
      break;
    case ToFree:
      s = State{};
      break;
    }
    return true;
  }
  case Mode::Name: {
    const size_t lo = (s.pinnedTool >= 0) ? size_t(s.pinnedTool) : 0;
    const size_t hi = (s.pinnedTool >= 0) ? (lo + 1) : spec_.tools.size();
    if (c == static_cast<unsigned char>(nameTerm_)) {
      for (size_t i = lo; i < hi; ++i)
        if (!s.buf.empty() && spec_.tools[i].name == s.buf) {
          s.tool = int16_t(i);
          s.used = 0;
          enterLit(s, L_NAME_END, ToAlt);
          return true;
        }
      return false;
    }
    if (c == '\n' || c == '\r')
      return false;
    s.buf.push_back(char(c));
    for (size_t i = lo; i < hi; ++i)
      if (startsWith(spec_.tools[i].name, s.buf))
        return true;
    return false;
  }
  case Mode::Alt: {
    s.buf.push_back(char(c));
    const bool paramOk = paramLeft(s), endOk = requiredDone(s);
    if (paramOk && s.buf == altParam_) {
      s.mode = Mode::PName;
      s.buf.clear();
      return true;
    }
    if (endOk && s.buf == altEnd_) {
      enterLit(s, L_END, ToFree);
      return true;
    }
    return (paramOk && startsWith(altParam_, s.buf)) || (endOk && startsWith(altEnd_, s.buf));
  }
  case Mode::PName: {
    const auto &t = spec_.tools[size_t(s.tool)];
    if (c == static_cast<unsigned char>(nameTerm_)) {
      if (s.buf.empty())
        return false;
      if (!t.anyParams) {
        size_t i = 0;
        while (i < t.params.size() && !(t.params[i] == s.buf && !(s.used >> i & 1)))
          ++i;
        if (i == t.params.size())
          return false;
        s.used |= uint64_t(1) << i;
      }
      enterLit(s, L_PNAME_END, ToValue);
      return true;
    }
    if (c == '\n' || c == '\r' || c == '<' || (spec_.format == GrammarFormat::Atem && (c == '>' || c == '&')))
      return false;
    s.buf.push_back(char(c));
    if (t.anyParams)
      return true;
    for (size_t i = 0; i < t.params.size(); ++i)
      if (!(s.used >> i & 1) && startsWith(t.params[i], s.buf))
        return true;
    return false;
  }
  case Mode::Value: {
    // Both `</parameter>` and `</atem:parameter>` contain `<` only at index 0, so mismatch falls back to (c=='<')?1:0.
    if (c == static_cast<unsigned char>(paramClose_[s.pos])) {
      if (++s.pos == paramClose_.size())
        enterLit(s, L_NL, ToAlt);
      return true;
    }
    s.pos = (c == '<') ? 1 : 0;
    return true;
  }
  }
  return false;
}

bool ToolGrammar::advance(State &s, uint32_t tok) const {
  if (tok >= vocab_.size())
    return false;
  if (spec_.format == GrammarFormat::Atem) {
    if (s.mode == Mode::Free) {
      if (tok == spec_.startTok) {
        s.mode = Mode::Header;
        s.buf.clear();
      }
      return true;
    }
    if (s.mode == Mode::Header) {
      if (tok == spec_.startTok) {
        s.buf.clear();
        return true;
      }
      if (tok == spec_.msgTok) {
        const std::string rec = parse_recipient(s.buf);
        if (rec == "self" || rec == "user" || rec == "commentary") {
          s = State{};
          return true;
        }
        int16_t pinned = -1;
        for (size_t i = 0; i < spec_.tools.size(); ++i)
          if (spec_.tools[i].name == rec) {
            pinned = int16_t(i);
            break;
          }
        s = State{};
        s.pinnedTool = pinned;
        enterLit(s, L_OPEN, ToName);
        return true;
      }
      if (vocab_.special(tok)) {
        s = State{};
        return true;
      }
      const std::string &hb = vocab_.bytes(tok);
      if (s.buf.size() < kMaxHeaderBuf)
        s.buf.append(hb, 0, std::min(hb.size(), kMaxHeaderBuf - s.buf.size()));
      return true;
    }
  } else {
    if (s.mode == Mode::Free) {
      if (tok == spec_.trigger)
        enterLit(s, L_OPEN, ToName);
      else if (spec_.thinkOpen && spec_.thinkClose && tok == *spec_.thinkOpen)
        s.mode = Mode::Think;
      return true;
    }
    if (s.mode == Mode::Think) {
      if (spec_.thinkClose && tok == *spec_.thinkClose)
        s.mode = Mode::Free;
      return true;
    }
  }
  const std::string &b = vocab_.bytes(tok);
  if (b.empty())
    return false;
  const bool special = vocab_.special(tok);
  State t = s;
  for (unsigned char c : b) {
    if (t.mode == Mode::Free)
      return false;
    if (special && (t.mode == Mode::Name || t.mode == Mode::PName || t.mode == Mode::Value))
      return false;
    if (!step(t, c))
      return false;
  }
  s = std::move(t);
  return true;
}

std::bitset<256> ToolGrammar::firstBytes(const State &s) const {
  std::bitset<256> out;
  auto next = [&out](const std::string &word, const std::string &prefix) {
    if (word.size() > prefix.size() && startsWith(word, prefix))
      out.set(static_cast<unsigned char>(word[prefix.size()]));
  };
  switch (s.mode) {
  case Mode::Free:
  case Mode::Think:
  case Mode::Header:
  case Mode::Value:
    out.set();
    break;
  case Mode::Lit:
    out.set(static_cast<unsigned char>(lits_[s.lit][s.pos]));
    break;
  case Mode::Name: {
    const size_t lo = (s.pinnedTool >= 0) ? size_t(s.pinnedTool) : 0;
    const size_t hi = (s.pinnedTool >= 0) ? (lo + 1) : spec_.tools.size();
    for (size_t i = lo; i < hi; ++i) {
      next(spec_.tools[i].name, s.buf);
      if (!s.buf.empty() && spec_.tools[i].name == s.buf)
        out.set(static_cast<unsigned char>(nameTerm_));
    }
    break;
  }
  case Mode::Alt:
    if (paramLeft(s))
      next(altParam_, s.buf);
    if (requiredDone(s))
      next(altEnd_, s.buf);
    break;
  case Mode::PName: {
    const auto &t = spec_.tools[size_t(s.tool)];
    if (t.anyParams) {
      out.set();
      out.reset('\n');
      out.reset('\r');
      out.reset('<');
      if (spec_.format == GrammarFormat::Atem) {
        out.reset('>');
        out.reset('&');
      }
      if (s.buf.empty())
        out.reset(static_cast<unsigned char>(nameTerm_));
      break;
    }
    for (size_t i = 0; i < t.params.size(); ++i)
      if (!(s.used >> i & 1)) {
        next(t.params[i], s.buf);
        if (!s.buf.empty() && t.params[i] == s.buf)
          out.set(static_cast<unsigned char>(nameTerm_));
      }
    break;
  }
  }
  return out;
}

ToolGrammar::Mask::Mask(const ToolGrammar &g, State s) : g_(&g), s_(std::move(s)), first_(g.firstBytes(s_)) {}

bool ToolGrammar::Mask::narrow() const {
  switch (s_.mode) {
  case Mode::Lit:
  case Mode::Name:
  case Mode::Alt:
    return true;
  case Mode::PName:
    return !g_->spec_.tools[size_t(s_.tool)].anyParams;
  default:
    return false;
  }
}

bool ToolGrammar::Mask::operator()(uint32_t tok) const {
  if (tok >= g_->vocab_.size())
    return false;
  if (active(s_)) {
    const std::string &b = g_->vocab_.bytes(tok);
    if (b.empty() || !first_.test(static_cast<unsigned char>(b[0])))
      return false;
  }
  State t = s_;
  return g_->advance(t, tok);
}

void ToolGrammar::force(State &s, uint32_t tok) const {
  State t = s;
  if (advance(t, tok))
    s = std::move(t);
  else if (spec_.format == GrammarFormat::Atem && tok == spec_.startTok) {
    s = State{};
    s.mode = Mode::Header;
  } else
    s = State{};
}

} // namespace eng
