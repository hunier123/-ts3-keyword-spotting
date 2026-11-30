class MicrophoneWindow extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ring = new Float32Array(sampleRate);
    this.hop = Math.round(sampleRate * 0.08);
    this.port.onmessage = ({data}) => {
      this.generation = data.generation;
      this.sequence = 0;
      this.ring.fill(0);
      this.writeIndex = 0;
      this.untilWindow = Math.round(sampleRate * 0.32);
    };
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel || this.generation === undefined) return true;

    for (const sample of channel) {
      this.ring[this.writeIndex] = sample;
      this.writeIndex = (this.writeIndex + 1) % this.ring.length;
      this.untilWindow -= 1;
      if (this.untilWindow === 0) {
        const window = new Float32Array(this.ring.length);
        window.set(this.ring.subarray(this.writeIndex));
        window.set(this.ring.subarray(0, this.writeIndex), this.ring.length - this.writeIndex);
        this.sequence += 1;
        this.port.postMessage({
          samples: window, generation: this.generation, sequence: this.sequence,
        }, [window.buffer]);
        this.untilWindow = this.hop;
      }
    }
    return true;
  }
}

registerProcessor("microphone-window", MicrophoneWindow);
