# Edit this one line: your test clip (or any source filter you use)
function TestSource()
{
    return LWLibavVideoSource("C:\test\video.mkv").ConvertToYV12().Trim(0, 999)
}
