import time, gradio as gr, edge_tts

async def test_https_voice(text, voice, rate):
    t0 = time.time()
    first_chunk_time = None
    audio_bytes = bytearray()

    communicate = edge_tts.Communicate(text, voice, rate=rate)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            if first_chunk_time is None:
                first_chunk_time = time.time() - t0
            audio_bytes.extend(chunk["data"])

    total_time = time.time() - t0
    out_file = "jarvis_https_test.mp3"
    with open(out_file, "wb") as f:
        f.write(audio_bytes)

    stats = (
        f"First Audio Chunk (Real Streaming Delay): {first_chunk_time:.2f}s | "
        f"Full Sentence Finished: {total_time:.2f}s"
    )
    print(stats)
    return out_file, stats

gr.Interface(
    fn=test_https_voice,
    inputs=[
        gr.Textbox(
            label="Test JARVIS Sentence",
            value="Well, well, well... look at that, Sir! Not a single crash, not a single delay—just pure, clean speed.",
            lines=3
        ),
        gr.Dropdown(
            choices=[
                "en-GB-RyanNeural",      # Best British JARVIS voice
                "en-GB-ThomasNeural",    # Calm, polite British butler tone
                "en-US-AndrewNeural",    # Warm, natural American voice
                "en-US-BrianNeural"      # Deep, calm American voice
            ],
            value="en-GB-RyanNeural",
            label="Cloud Neural Voice"
        ),
        gr.Dropdown(choices=["-5%", "+0%", "+5%", "+10%"], value="+5%", label="Speaking Speed")
    ],
    outputs=[
        gr.Audio(label="Generated Voice (Auto-Plays)", autoplay=True),
        gr.Textbox(label="Exact HTTPS Latency on Your Network")
    ],
    title="JARVIS Cloud HTTPS Voice Tester (edge-tts)"
).launch(server_name="127.0.0.1", server_port=8000)
