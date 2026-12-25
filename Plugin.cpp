#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using APVTS = juce::AudioProcessorValueTreeState;
enum { Wave, Bell, Detune, Tone, Attack, Decay, Sustain, Release, Chorus, Space, Volume, Count };
static const char* names[Count] = { "Wave","Bell","Detune","Tone","Attack","Decay","Sustain","Release","Chorus","Space","Volume" };

static const char* cats[8]  = { "Bells","Pads","Keys","Plucks","Leads","Bass","Strings","FX" };
static const char* moods[16] = { "Aqua","Glossy","Skyline","Bubble","Meadow","Crystal","Dewdrop","Horizon",
                                 "Lagoon","Sunbeam","Glass","Breeze","Ocean","Clover","Aurora","Pearl" };
// Wave Bell Detune Tone Attack Decay Sustain Release Chorus Space Volume
static const float base[8][Count] = {
 {.05f,.7f,.1f,.8f,0,.55f,.0f,.55f,.2f,.6f,.7f},  {.45f,.1f,.45f,.5f,.6f,.6f,.8f,.7f,.6f,.7f,.6f},
 {.2f,.35f,.15f,.65f,.02f,.5f,.35f,.3f,.35f,.3f,.7f}, {.6f,.2f,.2f,.6f,0,.25f,0,.25f,.3f,.45f,.75f},
 {.85f,.1f,.25f,.75f,.03f,.4f,.7f,.2f,.3f,.3f,.55f}, {.5f,.05f,.08f,.3f,0,.35f,.6f,.12f,.05f,.05f,.75f},
 {.9f,.0f,.5f,.55f,.45f,.5f,.85f,.55f,.5f,.55f,.55f}, {.3f,.85f,.7f,.6f,.35f,.7f,.4f,.8f,.8f,.85f,.5f} };

static float fastSin (double t) {   // t in [0,1), table instead of std::sin
  static const auto table = [] { std::array<float, 2048> a {};
    for (int i = 0; i < 2048; ++i) a[(size_t) i] = (float) std::sin (juce::MathConstants<double>::twoPi * i / 2048.0);
    return a; }();
  return table[(size_t) (t * 2048.0) & 2047];
}

struct Sound : juce::SynthesiserSound {
  bool appliesToNote (int) override { return true; }
  bool appliesToChannel (int) override { return true; }
};

struct Voice : juce::SynthesiserVoice {
  std::atomic<float>** p; juce::ADSR env;
  double a = 0, b = 0, m = 0, inc = 0; float l1 = 0, l2 = 0, vel = 0, bellEnv = 0;
  Voice (std::atomic<float>** params) : p (params) {}
  float v (int i) const { return p[i]->load(); }
  bool canPlaySound (juce::SynthesiserSound* s) override { return dynamic_cast<Sound*> (s) != nullptr; }
  void update() { env.setParameters ({ .002f + v(Attack)*v(Attack)*3.f, .02f + v(Decay)*v(Decay)*5.f,
                                       v(Sustain), .01f + v(Release)*v(Release)*5.f }); }
  void startNote (int note, float velocity, juce::SynthesiserSound*, int) override {
    a = b = m = 0; l1 = l2 = 0; vel = velocity; bellEnv = 1;
    inc = juce::MidiMessage::getMidiNoteInHertz (note) / getSampleRate();
    env.setSampleRate (getSampleRate()); update(); env.noteOn();
  }
  void stopNote (float, bool tail) override {
    if (tail) env.noteOff(); else { env.reset(); clearCurrentNote(); }
  }
  void pitchWheelMoved (int) override {}
  void controllerMoved (int, int) override {}
  static float osc (double t, double dt, float shape) {
    const float s = fastSin (t);
    const float tri = 1.f - 4.f * std::abs ((float) t - .5f);
    float saw = (float) (2 * t - 1);
    if (t < dt)          { double x = t / dt;       saw -= (float) (x + x - x * x - 1); }
    else if (t > 1 - dt) { double x = (t - 1) / dt; saw -= (float) (x * x + x + x + 1); }
    return shape < .5f ? s + (tri - s) * shape * 2 : tri + (saw - tri) * (shape - .5f) * 2;
  }
  void renderNextBlock (juce::AudioBuffer<float>& out, int start, int num) override {
    if (! isVoiceActive()) return;
    update();
    const float sr = (float) getSampleRate();
    const float hz = juce::jmin (sr * .45f, 120.f * std::pow (150.f, v(Tone)));
    const float g = 1.f - std::exp (-juce::MathConstants<float>::twoPi * hz / sr);
    const double det = 1.0 + v(Detune) * .012;
    const float wave = v(Wave), amount = v(Bell);
    const float fall = std::exp (-1.f / (sr * .6f));
    for (int i = start; i < start + num; ++i) {
      const float bell = amount > .01f ? fastSin (m) * bellEnv * amount : 0.f;
      float x = .5f * (osc (a, inc, wave) + osc (b, inc * det, wave));
      x += .5f * bell * fastSin (a);
      l1 += g * (x - l1); l2 += g * (l1 - l2);
      const float y = l2 * env.getNextSample() * vel * .22f;
      for (int c = 0; c < out.getNumChannels(); ++c) out.addSample (c, i, y);
      a += inc; a -= std::floor (a); b += inc * det; b -= std::floor (b);
      m += inc * 3.5; m -= std::floor (m); bellEnv *= fall;
      if (! env.isActive()) { clearCurrentNote(); break; }
    }
  }
};

static APVTS::ParameterLayout layout() {
  APVTS::ParameterLayout l;
  for (int i = 0; i < Count; ++i)
    l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { names[i], 1 }, names[i], 0.f, 1.f, base[0][i]));
  return l;
}

struct Proc : juce::AudioProcessor {
  APVTS state; std::atomic<float>* raw[Count];
  juce::Synthesiser synth; juce::MidiKeyboardState keys;
  juce::dsp::Chorus<float> chorus; juce::Reverb reverb; int program = 0;

  Proc() : AudioProcessor (BusesProperties().withOutput ("Out", juce::AudioChannelSet::stereo(), true)),
           state (*this, nullptr, "AeroBloom", layout()) {
    for (int i = 0; i < Count; ++i) raw[i] = state.getRawParameterValue (names[i]);
    for (int i = 0; i < 8; ++i) synth.addVoice (new Voice (raw));
    synth.addSound (new Sound());
    load (0);
  }
  void load (int index) {
    program = juce::jlimit (0, 127, index);
    juce::Random r (1000 + program * 77);
    for (int i = 0; i < Count; ++i) {
      float x = base[program / 16][i];
      if (i != Volume) x = juce::jlimit (0.f, 1.f, x + (r.nextFloat() - .5f) * .3f);
      state.getParameter (names[i])->setValueNotifyingHost (x);
    }
  }
  void prepareToPlay (double sr, int block) override {
    synth.setCurrentPlaybackSampleRate (sr); reverb.setSampleRate (sr);
    chorus.prepare ({ sr, (juce::uint32) block, 2 });
    chorus.setRate (.6f); chorus.setDepth (.25f); chorus.setCentreDelay (9.f); chorus.setFeedback (0);
  }
  void releaseResources() override {}
  void processBlock (juce::AudioBuffer<float>& buf, juce::MidiBuffer& midi) override {
    juce::ScopedNoDenormals nd; buf.clear();
    keys.processNextMidiBuffer (midi, 0, buf.getNumSamples(), true);
    synth.renderNextBlock (buf, midi, 0, buf.getNumSamples());
    juce::dsp::AudioBlock<float> block (buf);
    chorus.setMix (raw[Chorus]->load() * .5f);
    if (raw[Chorus]->load() > .05f) chorus.process (juce::dsp::ProcessContextReplacing<float> (block));
    juce::Reverb::Parameters rv;
    rv.roomSize = .5f + raw[Space]->load() * .4f;
    rv.wetLevel = raw[Space]->load() * .35f; rv.dryLevel = .8f;
    reverb.setParameters (rv);
    if (raw[Space]->load() > .05f) reverb.processStereo (buf.getWritePointer (0), buf.getWritePointer (1), buf.getNumSamples());
    buf.applyGain (raw[Volume]->load() * 1.4f);
  }
  const juce::String getName() const override { return "Aero Bloom"; }
  bool acceptsMidi() const override { return true; }
  bool producesMidi() const override { return false; }
  double getTailLengthSeconds() const override { return 6.0; }
  int getNumPrograms() override { return 128; }
  int getCurrentProgram() override { return program; }
  void setCurrentProgram (int i) override { if (i != program) load (i); }
  const juce::String getProgramName (int i) override { return juce::String (moods[i % 16]) + " " + cats[i / 16]; }
  void changeProgramName (int, const juce::String&) override {}
  void getStateInformation (juce::MemoryBlock& d) override {
    auto t = state.copyState(); t.setProperty ("program", program, nullptr);
    if (auto xml = t.createXml()) copyXmlToBinary (*xml, d);
  }
  void setStateInformation (const void* d, int n) override {
    if (auto xml = getXmlFromBinary (d, n)) {
      auto t = juce::ValueTree::fromXml (*xml);
      program = t.getProperty ("program", 0); state.replaceState (t);
    }
  }
  bool hasEditor() const override { return true; }
  juce::AudioProcessorEditor* createEditor() override;
};

struct Gloss : juce::LookAndFeel_V4 {
  void drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float pos,
                         float from, float to, juce::Slider&) override {
    auto r = juce::Rectangle<int> (x, y, w, h).toFloat();
    const float d = juce::jmin (r.getWidth(), r.getHeight()) - 8;
    r = r.withSizeKeepingCentre (d, d);
    g.setGradientFill ({ juce::Colour (0xffd9f8ff), r.getCentreX(), r.getY(),
                         juce::Colour (0xff0a84d8), r.getCentreX(), r.getBottom(), false });
    g.fillEllipse (r);
    g.setColour (juce::Colours::white.withAlpha (.65f));
    g.fillEllipse (r.getX() + d * .18f, r.getY() + d * .05f, d * .64f, d * .38f);
    g.drawEllipse (r, 2);
    const float an = from + pos * (to - from);
    g.setColour (juce::Colour (0xff063a63));
    g.drawLine ({ r.getCentre(), r.getCentre().getPointOnCircumference (d * .42f, an) }, 3);
  }
};

struct Editor : juce::AudioProcessorEditor {
  Proc& p; Gloss look; juce::ComboBox presets; juce::TextButton prev { "<" }, next { ">" };
  juce::Slider knobs[Count]; std::unique_ptr<APVTS::SliderAttachment> att[Count];
  juce::MidiKeyboardComponent kb; juce::Image backdrop;

  Editor (Proc& pr) : AudioProcessorEditor (pr), p (pr), kb (pr.keys, juce::MidiKeyboardComponent::horizontalKeyboard) {
    setLookAndFeel (&look);
    for (int i = 0; i < 128; ++i) {
      if (i % 16 == 0) presets.addSectionHeading (cats[i / 16]);
      presets.addItem (p.getProgramName (i), i + 1);
    }
    presets.setSelectedId (p.program + 1, juce::dontSendNotification);
    presets.onChange = [this] { p.setCurrentProgram (presets.getSelectedId() - 1); };
    prev.onClick = [this] { presets.setSelectedId ((p.program + 127) % 128 + 1); };
    next.onClick = [this] { presets.setSelectedId ((p.program + 1) % 128 + 1); };
    for (auto* c : std::initializer_list<juce::Component*> { &presets, &prev, &next, &kb }) addAndMakeVisible (c);
    for (int i = 0; i < Count; ++i) {
      knobs[i].setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
      knobs[i].setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
      addAndMakeVisible (knobs[i]);
      att[i] = std::make_unique<APVTS::SliderAttachment> (p.state, names[i], knobs[i]);
    }
    backdrop = juce::Image (juce::Image::RGB, 660, 420, true);
    { juce::Graphics g (backdrop); drawBackdrop (g); }
    setOpaque (true); setSize (660, 420);
  }
  ~Editor() override { setLookAndFeel (nullptr); }
  static juce::Rectangle<int> cell (int i) { return { 30 + (i % 6) * 100, 100 + (i / 6) * 105, 100, 80 }; }
  void paint (juce::Graphics& g) override { g.drawImageAt (backdrop, 0, 0); }
  void drawBackdrop (juce::Graphics& g) {
    g.setGradientFill ({ juce::Colour (0xff1e9be8), 0, 0, juce::Colour (0xffc8f4ff), 0, 300, false });
    g.fillAll();
    juce::Path hill; hill.startNewSubPath (0, 310); hill.quadraticTo (220, 220, 660, 330);
    hill.lineTo (660, 420); hill.lineTo (0, 420); hill.closeSubPath();
    g.setColour (juce::Colour (0xff6fcf3a)); g.fillPath (hill);
    juce::Random r (7);
    for (int i = 0; i < 18; ++i) {
      const float x = r.nextFloat() * 640, y = r.nextFloat() * 320, d = 12 + r.nextFloat() * 46;
      g.setColour (juce::Colours::white.withAlpha (.18f)); g.fillEllipse (x, y, d, d);
      g.setColour (juce::Colours::white.withAlpha (.6f));
      g.drawEllipse (x, y, d, d, 1); g.fillEllipse (x + d * .2f, y + d * .15f, d * .25f, d * .18f);
    }
    g.setColour (juce::Colours::white.withAlpha (.35f));
    g.fillRoundedRectangle (15, 90, 630, 220, 18);
    g.setFont (juce::Font (juce::FontOptions (28.f, juce::Font::bold)));
    g.setColour (juce::Colours::white); g.drawText ("Aero Bloom", 20, 20, 200, 40, juce::Justification::left);
    g.setFont (juce::Font (juce::FontOptions (14.f, juce::Font::bold)));
    g.setColour (juce::Colour (0xff063a63));
    for (int i = 0; i < Count; ++i)
      g.drawText (names[i], cell (i).translated (0, 80).withHeight (18), juce::Justification::centred);
  }
  void resized() override {
    prev.setBounds (250, 26, 34, 30); presets.setBounds (290, 26, 300, 30); next.setBounds (596, 26, 34, 30);
    for (int i = 0; i < Count; ++i) knobs[i].setBounds (cell (i));
    kb.setBounds (15, 330, 630, 75);
  }
};

juce::AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
