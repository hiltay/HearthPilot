using HsSim;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static class MulliganOrderProof
{
    [GroupProof("mulligan-order")]
    internal static void Run()
    {
        // Face Mage from exp/standard-decks-legend18.json. Keep the proof independent of the experiment host.
        const string code = "AAECAf0EBLKHB7OHB4i+B+H2Bw35mwfopQeLsQfWsgfWvAeSxAesxgeqyQed2QeT2get2gf79Qe/jAgAAA==";
        var cards = DeckSerializer.Deserialize(code).GetCards()
            .SelectMany(pair => Enumerable.Repeat(pair.Key, pair.Value)).ToList();
        Core2026Proof.Check(cards.Count == 30, "mulligan fixture requires a complete deck");
        bool sawOtherCopy = false, sawReturnedDraw = false;
        for (int count = 0; count <= 4; count++)
        for (int seed = 9001; seed <= 9300; seed++)
        {
            var game = new Game(new GameConfig
            {
                StartPlayer = 1, RandomSeed = seed, Shuffle = true, SkipMulligan = false, History = true, Logging = false,
                Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE,
                Player1Deck = cards.ToList(), Player2Deck = cards.ToList()
            });
            game.StartGame();
            Replace(game.Player2, count);
            var returned = Replace(game.Player1, count);
            var top = game.Player1.DeckZone.TopCard;
            if (count == 2)
                sawOtherCopy |= game.Player1.HandZone.Take(count).Any(x => returned.Any(y => x.Card.Id == y.Card.Id));
            game.MainBegin();
            // Shatter may change either hand size as the turn starts. Check the actual draw event.
            var draw = game.HistoryFacts.Query.HandEntries().Single(x => x.EntryKind == HistoryHandEntryKind.TurnStartDraw);
            Core2026Proof.Check(game.Step == Step.MAIN_ACTION && draw.ControllerId == game.Player1.Id &&
                draw.EntityId == top.Id && game.Player1.DeckZone.Count == 26, $"seed={seed} normal first draw");
            if (count == 2) sawReturnedDraw |= returned.Any(x => x.Id == draw.EntityId);
        }
        Core2026Proof.Check(sawOtherCopy && sawReturnedDraw, "another copy can be dealt and a returned entity can be drawn on turn one");
        ShortDeck();
        Console.WriteLine("PASS mulligan order, physical copies, first draw and short decks");
    }

    private static IPlayable[] Replace(Controller player, int count)
    {
        var game = player.Game;
        var hand = player.HandZone.ToArray();
        var deck = player.DeckZone.ToArray();
        var offered = hand.Where(x => x.Card.Id != "GAME_005").ToArray();
        var returned = offered.Take(count).ToArray();
        var keep = offered.Skip(count).Select(x => x.Id).Order().ToArray();
        string where = $"mulligan seed={game.Seed} P{player.PlayerId} replace={returned.Length}: ";
        void Check(bool ok, string message) => Core2026Proof.Check(ok, where + message);
        Check(offered.Length == (player == game.FirstPlayer ? 3 : 4) &&
            hand.Length == (player == game.FirstPlayer ? 3 : 5), "opening slots and Coin");
        var task = Simulation.Legal(game).OfType<ChooseTask>()
            .Single(t => t.Controller == player && t.Choices.SequenceEqual(keep));
        long cursor = game.Random.DrawCount;
        int history = game.PowerHistory.Full.Count, drawn = player.NumCardsDrawnThisTurn;

        // Simulation.Process would also start turn one after the last answer.
        Check(game.Process(task) && player.Choice == null && player.MulliganState == Mulligan.DONE &&
            game.Step == Step.BEGIN_MULLIGAN, "accepted before turn one");
        var dealt = player.HandZone.Take(returned.Length).ToArray();
        Check(!dealt.Select(x => x.Id).Intersect(returned.Select(x => x.Id)).Any(), "redrew a rejected entity");
        Check(dealt.SequenceEqual(deck.Reverse().Take(returned.Length)) &&
            player.HandZone.Skip(returned.Length).SequenceEqual(hand.Skip(returned.Length)), "replacements, keeps and Coin in slot order");
        var ids = hand.Concat(deck).Select(x => x.Id).Order();
        Check(player.HandZone.Select((x, i) => x.Zone == player.HandZone && x.ZonePosition == i).All(ok => ok) &&
            returned.All(x => x.Zone == player.DeckZone) && player.DeckZone.Count == deck.Length &&
            ids.SequenceEqual(player.HandZone.Concat(player.DeckZone).Select(x => x.Id).Order()), "hand and deck conserve entities");
        Check(game.Random.DrawCount == cursor + returned.Length && player.NumCardsDrawnThisTurn == drawn &&
            !game.HistoryFacts.Query.Shuffles().Any(), "one random insertion per return, no gameplay draw or shuffle");
        var events = game.PowerHistory.Full.Skip(history);
        Check(events.OfType<PowerHistoryShowEntity>().Select(x => x.Entity.Id).SequenceEqual(dealt.Select(x => x.Id)) &&
            events.OfType<PowerHistoryHideEntity>().Select(x => x.EntityID).SequenceEqual(returned.Select(x => x.Id)),
            "show replacements and hide returns");
        return returned;
    }

    private static void ShortDeck()
    {
        foreach (bool excluded in new[] { false, true })
        {
            // Only one replacement is eligible. The other slots must stay put even if a pending source remains.
            var cards = new[] { "CS2_182", "CS2_231", "CS2_120", "TLC_426" };
            var game = B15GameSetupProof.Opening(excluded ? cards.Prepend("TIME_020").ToArray() : cards);
            var player = game.Player1;
            var hand = player.HandZone.ToArray();
            var replacement = player.DeckZone.Single(x => x.Card.Id != "TIME_020");
            Core2026Proof.Check(hand[0].Card.IsQuest && game.Process(ChooseTask.Mulligan(player, new())), "replace the guaranteed quest");
            Core2026Proof.Check(player.HandZone.SequenceEqual(new[] { replacement, hand[1], hand[2] }) && hand[0].Zone == player.DeckZone &&
                player.DeckZone.Count == (excluded ? 2 : 1), "only the replaced quest goes back into the short deck");
        }
    }
}
