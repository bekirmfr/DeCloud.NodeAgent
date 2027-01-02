using DeCloud.NodeAgent.Infrastructure.Services;
using Xunit;
using Xunit.Abstractions;

namespace DeCloud.NodeAgent.Tests;

/// <summary>The limit on a simulated line, second by second.</summary>
public class LearnedLimitTests(ITestOutputHelper output)
{
    /// <summary>A line with a queue at the provider, as deep as <c>QueueMs</c>, and VMs that want <c>Wanted</c> Mbps.</summary>
    private sealed class Line(double mbps, double startMbps, double? usualPing = null)
    {
        public double Mbps = mbps, Wanted = 1000, PingMs = 180, Jitter = 5, QueueMs = 300, Others;
        private readonly LineLearner _learner = new((long)(startMbps * 1e6), 10_000_000, usualPing);
        public LearnedLimit Limit => _learner.Down;
        private readonly Random _random = new(1);
        private double _sending, _waiting;
        public double Through { get; private set; }
        public double WaitingMs => _waiting / Mbps * 1000;

        /// <summary>Downloads are running and the queue is full already.</summary>
        public void Fill() => (_sending, _waiting) = (Mbps * 1.05, QueueMs / 1000 * Mbps);

        public void Second()
        {
            var may = Math.Min(Wanted, Limit.Limit / 1e6);
            _sending = Math.Min(may, Math.Max(0.3, _sending) * 1.5 + 0.2); // connections get faster step by step
            _waiting = Math.Clamp(_waiting + _sending + Others - Mbps, 0, QueueMs / 1000 * Mbps);
            Through = Math.Min(_sending, Math.Max(Mbps - Others, Mbps * _sending / (_sending + Others + 0.001))) * (1 - _random.NextDouble() * 0.04);
            if (_sending > Mbps) _sending = Math.Max(Through, _sending * 0.8); // losses slow them down
            var ping = PingMs + WaitingMs + _random.NextDouble() * Jitter + (_random.Next(10) == 0 ? Jitter * 10 : 0);
            _learner.Next(Through * 1e6, Through * 1e6 * 0.02, ping);
        }

        public int SecondsUntil(Func<bool> reached, int atMost)
        {
            for (var s = 1; s <= atMost; s++)
            {
                Second();
                if (reached()) return s;
            }
            return int.MaxValue;
        }

        public (double Through, double Limit, double Waiting, double HighestLimit) Average(int seconds)
        {
            double through = 0, limit = 0, waiting = 0, highest = 0;
            for (var s = 0; s < seconds; s++)
            {
                Second();
                through += Through; limit += Limit.Limit / 1e6; waiting += WaitingMs;
                highest = Math.Max(highest, Limit.Limit / 1e6);
            }
            return (through / seconds, limit / seconds, waiting / seconds, highest);
        }
    }

    private void Say(string what, object value) => output.WriteLine($"{what}: {value}");

    [Theory]
    [InlineData(20, 2, 300, 5)]     // MSI, 2 January
    [InlineData(20, 1, 300, 30)]    // a phone network, whose pings jump
    [InlineData(60, 10, 0, 5)]      // a provider that throws away what is too much, without a queue
    [InlineData(600, 50, 100, 2)]
    public void It_finds_the_speed_of_the_line_and_stays_near_it(double mbps, double start, double queue, double jitter)
    {
        var line = new Line(mbps, start) { QueueMs = queue, Jitter = jitter };

        var found = line.SecondsUntil(() => line.Through >= mbps * 0.85, 120);
        line.Average(30);
        var then = line.Average(600);

        Say($"{mbps} from {start}", $"found after {found} s, then {then}");
        Assert.InRange(found, 1, 90);
        Assert.InRange(then.Through, mbps * 0.85, mbps);
        Assert.InRange(then.Limit, mbps * 0.85, mbps * 1.1);
        Assert.InRange(then.Waiting, 0, 60);
    }

    [Fact]
    public void When_the_line_gets_slower_it_follows_and_when_it_is_fast_again_too()
    {
        var line = new Line(60, 57);
        line.Average(60);

        line.Mbps = 10;
        var down = line.SecondsUntil(() => line.Limit.Limit < 12e6, 300);
        line.Average(30);
        var then = line.Average(300);
        line.Mbps = 60;
        var up = line.SecondsUntil(() => line.Through > 50, 300);

        Say("slower", $"down after {down} s, then {then}, up after {up} s");
        Assert.InRange(down, 1, 60);
        Assert.InRange(then.Through, 8, 10);
        Assert.InRange(up, 1, 150);
    }

    /// <summary>While the limit is above the line, the provider's queue decides who gets what, not the plans.</summary>
    [Fact]
    public void It_rarely_tries_for_more_than_the_line_has()
    {
        var line = new Line(57.5, 54) { PingMs = 1, QueueMs = 100 };
        var above = Enumerable.Range(0, 60).Count(_ => { line.Second(); return line.Limit.Limit > 57.5e6; });
        Say("seconds of 60 above the line", above);
        Assert.InRange(above, 0, 8); // 11 with long steps and short rests
    }

    /// <summary>Found in the lab: each download that ended during a try took 5% away.</summary>
    [Fact]
    public void A_download_that_ends_says_nothing_about_the_line()
    {
        var limit = new LearnedLimit(54_000_000);
        for (var download = 0; download < 10; download++)
        {
            while (limit.Limit <= 54_000_000) limit.Next(53_000_000, full: false, queue: false);
            for (var s = 0; s < 30; s++) limit.Next(1_000_000, full: false, queue: false);
            Assert.Equal(54_000_000, limit.Limit);
        }
    }

    /// <summary>Also found in the lab: the only VM has all of its plan, 50 Mbps, and the line has more.</summary>
    [Fact]
    public void A_vm_that_has_all_of_its_plan_is_not_taken_for_a_full_line()
    {
        var line = new Line(60, 49.9) { Wanted = 48, PingMs = 1, Jitter = 1 };
        line.Average(60);
        var then = line.Average(600);
        Say("plan of 48", then);
        Assert.InRange(then.Through, 46, 48);

        line.Wanted = 1000;
        Assert.InRange(line.SecondsUntil(() => line.Through > 52, 120), 1, 60);
    }

    /// <summary>A shallow queue: pings take 15 ms longer, far from slow.</summary>
    [Fact]
    public void It_stays_below_a_line_with_a_short_queue()
    {
        var line = new Line(57.5, 58.5) { PingMs = 1, QueueMs = 18, Jitter = 1 };
        line.Average(60);
        var then = line.Average(600);
        Say("short queue", then);
        Assert.InRange(then.Limit, 50, 57.5);
        Assert.InRange(then.Waiting, 0, 5);
    }

    /// <summary>Found in the lab: the node's program started again on a full line and took its slow pings for usual.</summary>
    [Fact]
    public void After_a_restart_on_a_full_line_it_still_knows_how_fast_pings_are()
    {
        var line = new Line(57.5, 61.7, usualPing: 1) { PingMs = 1, QueueMs = 105, Jitter = 1 };
        line.Fill();
        line.Average(30);
        var then = line.Average(300);
        Say("after a restart", then);
        Assert.InRange(then.Waiting, 0, 20);
        Assert.InRange(then.Through, 57.5 * 0.85, 57.5);
    }

    /// <summary>What was saved may be from another line, a nearer one.</summary>
    [Fact]
    public void Another_line_after_a_restart_is_not_taken_for_a_full_one_for_long()
    {
        var line = new Line(60, 50, usualPing: 1) { PingMs = 180 };
        line.Average(120);
        var then = line.Average(300);
        Say("another line after a restart", then);
        Assert.InRange(then.Through, 51, 60);
    }

    [Fact]
    public void A_step_that_it_only_tries_is_not_what_it_learned()
    {
        var limit = new LearnedLimit(54_000_000);
        limit.Next(53_000_000, full: false, queue: false);
        limit.Next(53_000_000, full: false, queue: false);
        Assert.True(limit.Limit > 54_000_000);
        Assert.Equal(54_000_000, limit.Proven);
    }

    /// <summary>Found in the lab: it went lower a second time while the queue was already getting shorter.</summary>
    [Fact]
    public void While_the_queue_gets_shorter_it_doesnt_go_lower_again()
    {
        var line = new LineLearner(13_700_000, 54_000_000, usualPing: 1);
        foreach (var ms in new[] { 297, 284, 288, 293, 301, 300 }) line.Next(9_600_000, 100_000, ms);
        var first = line.Down.Limit;
        foreach (var ms in new[] { 262, 254, 217, 160, 102, 44, 0 }) line.Next(8_400_000, 100_000, ms);
        Assert.InRange(first, 8_000_000, 9_000_000);
        Assert.Equal(first, line.Down.Limit);
    }

    [Fact]
    public void Quiet_vms_change_nothing()
    {
        var line = new Line(60, 30) { Wanted = 3, Jitter = 20 };
        line.Average(600);
        Assert.Equal(30_000_000, line.Limit.Limit);
    }

    [Fact]
    public void Another_line_that_is_farther_away_is_not_taken_for_a_full_one_for_long()
    {
        var line = new Line(20, 19) { PingMs = 40 };
        line.Average(60);
        line.PingMs = 250;
        line.Average(120);
        var then = line.Average(120);
        Say("farther", then);
        Assert.InRange(then.Through, 16, 20);
    }

    [Fact]
    public void Other_programs_slow_the_vms_down_but_dont_stop_them()
    {
        var line = new Line(20, 19);
        line.Average(60);
        line.Others = 12;
        line.Average(60);
        var then = line.Average(60);
        Say("next to others", then);
        Assert.InRange(then.Through, 4, 9);
        line.Others = 0;
        Assert.InRange(line.SecondsUntil(() => line.Through > 16, 120), 1, 120);
    }

    [Fact]
    public void A_better_test_result_raises_it_and_a_worse_one_doesnt_lower_it()
    {
        var limit = new LearnedLimit(5_000_000);
        limit.AtLeast(2_000_000);
        Assert.Equal(5_000_000, limit.Limit);
        limit.AtLeast(20_000_000);
        Assert.Equal(20_000_000, limit.Limit);
    }

    [Fact]
    public void Without_pings_the_limit_stays_as_it_was_measured()
    {
        var line = new LineLearner(5_000_000, 5_000_000);
        for (var s = 0; s < 60; s++) line.Next(4_990_000, 4_990_000, null);
        Assert.Equal((5_000_000, 5_000_000), (line.Down.Limit, line.Up.Limit));
    }

    [Fact]
    public void Only_the_direction_that_is_full_goes_down()
    {
        var line = new LineLearner(20_000_000, 20_000_000);
        for (var s = 0; s < 10; s++) line.Next(1_500_000, 1_000_000, 40);
        for (var s = 0; s < 5; s++) line.Next(19_000_000, 1_500_000, 300);
        Assert.True(line.Down.Limit < 20_000_000);
        Assert.Equal(20_000_000, line.Up.Limit);
    }

    [Fact]
    public void Pings_that_are_lost_or_slow_once_say_nothing()
    {
        var pings = new PingWatch();
        foreach (var ms in new double?[] { 40, 41, 900, null, 42 }) pings.Add(ms, quiet: true);
        Assert.True(pings.Knows);
        Assert.False(pings.Slow);
        foreach (var ms in new double?[] { 400, 300, 500, 450 }) pings.Add(ms, quiet: false);
        Assert.True(pings.Slow);
        for (var i = 0; i < 5; i++) pings.Add(null, quiet: false);
        Assert.False(pings.Knows);
        Assert.False(pings.Slow);
    }
}
