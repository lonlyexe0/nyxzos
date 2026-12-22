// TCP client for a Unity-side NYXZOS protocol/1 endpoint. One UTF-8 JSON object per line.
using System;
using System.IO;
using System.Net.Sockets;
using System.Text;

namespace NyxzosBridge
{
    public sealed class TcpJsonLineClient : IDisposable
    {
        private readonly TcpClient client;
        private readonly StreamReader reader;
        private readonly StreamWriter writer;

        public TcpJsonLineClient(string host, int port, int timeoutMilliseconds = 10000)
        {
            client = new TcpClient { ReceiveTimeout = timeoutMilliseconds, SendTimeout = timeoutMilliseconds };
            client.Connect(host, port);
            var stream = client.GetStream();
            reader = new StreamReader(stream, new UTF8Encoding(false), false, 4096, true);
            writer = new StreamWriter(stream, new UTF8Encoding(false), 4096, true) { NewLine = "\n", AutoFlush = true };
        }

        public void Send(string validatedJson)
        {
            if (String.IsNullOrWhiteSpace(validatedJson) || validatedJson.IndexOf('\n') >= 0 || validatedJson.IndexOf('\r') >= 0)
                throw new ArgumentException("One non-empty JSON object is required per line.", nameof(validatedJson));
            writer.WriteLine(validatedJson);
        }

        public string Receive() => reader.ReadLine();

        public void Dispose()
        {
            reader.Dispose();
            writer.Dispose();
            client.Close();
        }
    }
}
