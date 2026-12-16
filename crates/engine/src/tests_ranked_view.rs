//! The ranked view (`Filter.ordered_only`, spec 5.3 and 5.3a): a list shown in its own order under any sort, with
//! stacks expanded, no Custom Order drag, and nothing of it left in chips, presets or an emptied filter.

use lcc_catalog::{Filter, PhotoId};
use serde_json::json;

use crate::{LibrarySource, Session};

fn demo() -> Session {
    Session::with_demo()
}

/// A fixed shuffle of the first `n` photos of the library: not in any sort's order.
fn ranking(s: &mut Session, n: usize) -> Vec<PhotoId> {
    let mut v: Vec<PhotoId> = s.visible_cloned().into_iter().take(n).collect();
    let k = v.len() / 3;
    v.rotate_left(k.max(1));
    let last = v.len() - 1;
    v.swap(0, last);
    v.reverse();
    v
}

#[test]
fn the_list_is_shown_in_its_own_order_under_every_sort_and_direction() {
    let mut s = demo();
    let list = ranking(&mut s, 9);
    for key in ["captureDate", "rating", "fileName", "fileSize", "importDate", "editDate"] {
        for ascending in [true, false] {
            s.execute("library.sort", &json!({"key": key, "ascending": ascending})).unwrap();
            s.show_ranked(list.clone(), 1);
            assert_eq!(s.visible_cloned(), list, "sort {key} ascending {ascending}");
        }
    }
    // the flag does not change the sort the user chose
    assert_eq!(s.sort.key, lcc_catalog::SortKey::EditDate);
}

#[test]
fn the_default_filter_and_a_plain_only_list_never_write_the_flag() {
    assert!(!serde_json::to_string(&Filter::default()).unwrap().contains("orderedOnly"));
    let f = Filter { only: vec![PhotoId(1)], ordered_only: true, ..Filter::default() };
    let text = serde_json::to_string(&f).unwrap();
    assert!(text.contains("\"orderedOnly\":true"), "{text}");
    assert_eq!(serde_json::from_str::<Filter>(&text).unwrap(), f);
    // a filter written by an older build has no such field
    assert!(!serde_json::from_str::<Filter>("{}").unwrap().ordered_only);
}

#[test]
fn an_emptied_list_ends_the_ranked_view_whoever_emptied_it() {
    let mut s = demo();
    let list = ranking(&mut s, 5);
    // library.filter deep-merges: clearing only the ids used to leave the flag behind
    s.show_ranked(list.clone(), 1);
    s.execute("library.filter", &json!({"only": []})).unwrap();
    s.visible();
    assert!(!s.filter.ordered_only);
    assert_eq!(s.filter, Filter::default());
    // reconcile_view alone does it, with no other call
    s.filter.ordered_only = true;
    s.reconcile_view();
    assert!(!s.filter.ordered_only);
    // an explicit empty result is not a ranking either
    s.show_ranked(Vec::new(), 1);
    assert!(!s.filter.ordered_only && s.filter.only_none);
}

#[test]
fn the_only_n_photos_chip_clears_to_the_default_filter() {
    let mut s = demo();
    let list = ranking(&mut s, 5);
    s.show_ranked(list, 1);
    let chips = crate::filter_chips(&s.filter, &s.catalog);
    assert_eq!(chips.iter().map(|c| c.label.as_str()).collect::<Vec<_>>(), ["Only 5 photos"]);
    s.execute("library.filter", &chips[0].clear).unwrap();
    assert_eq!(s.filter, Filter::default(), "an album's own order and the exact tally need the default filter");
    assert_eq!(s.visible_cloned().len(), s.catalog.len());
    // the AI search chip clears the same way
    let again = ranking(&mut s, 5);
    s.show_ranked(again, 1);
    s.filter.semantic = Some("sunset".into());
    let chips = crate::filter_chips(&s.filter, &s.catalog);
    assert_eq!(chips.len(), 1, "{chips:?}");
    s.execute("library.filter", &chips[0].clear).unwrap();
    assert_eq!(s.filter, Filter::default());
}

#[test]
fn a_ranked_view_clears_a_semantic_search_and_forgets_a_shelved_filter() {
    let mut s = demo();
    s.filter.semantic = Some("sunset".into());
    s.filter.rating = 1;
    s.execute("library.toggleFilters", &json!({})).unwrap();
    assert!(s.filters_off());
    let list = ranking(&mut s, 4);
    s.show_ranked(list, 1);
    assert!(s.filter.semantic.is_none());
    assert!(!s.filters_off(), "Enable Filters has nothing to bring back");
    assert!(s.filter.ordered_only);
    // Find Similar after a ranked view is the similar photos, not the ranking
    let three = ranking(&mut s, 3);
    s.show_only(three);
    assert!(!s.filter.ordered_only);
}

#[test]
fn saved_presets_keep_the_rule_and_not_the_result_set() {
    let mut s = demo();
    s.filter.rating = 3;
    let six = ranking(&mut s, 6);
    s.show_ranked(six, 1);
    s.execute("filter.savePreset", &json!({"name": "Rule"})).unwrap();
    let saved = s.filter_presets.iter().find(|f| f.name == "Rule").unwrap().filter.clone();
    assert_eq!(saved.rating, 3);
    assert!(saved.only.is_empty() && !saved.only_none && !saved.ordered_only);
    // a filter that is only a result set is no rule
    let mut s = demo();
    let six = ranking(&mut s, 6);
    s.show_ranked(six, 1);
    assert!(s.execute("filter.savePreset", &json!({"name": "Nothing"})).is_err());
    assert!(s.filter_presets.is_empty());
    // the live filter is untouched
    assert!(s.filter.ordered_only && s.filter.only.len() == 6);
}

#[test]
fn a_collapsed_stack_shows_every_member_while_ranked() {
    let mut s = demo();
    let ids = s.visible_cloned();
    let stacked: Vec<u64> = ids.iter().take(3).map(|p| p.0).collect();
    s.execute("stack.group", &json!({"ids": stacked, "collapsed": true})).unwrap();
    assert_eq!(s.visible_cloned().iter().filter(|p| stacked.contains(&p.0)).count(), 1, "collapsed: one member shows");
    // rank the three, best last in stack order
    let list: Vec<PhotoId> = [stacked[2], stacked[0], stacked[1]].iter().map(|i| PhotoId(*i)).collect();
    s.show_ranked(list.clone(), 1);
    assert_eq!(s.visible_cloned(), list, "every member, in rank order");
    // ending the ranked view collapses it again
    s.execute("library.clearFilter", &json!({})).unwrap();
    assert_eq!(s.visible_cloned().iter().filter(|p| stacked.contains(&p.0)).count(), 1);
}

#[test]
fn a_ranked_view_is_not_any_collections_custom_order() {
    let mut s = demo();
    let ids: Vec<u64> = s.visible_cloned().iter().take(4).map(|p| p.0).collect();
    s.execute("library.select", &json!({"ids": ids, "active": ids[0]})).unwrap();
    let a = s.execute("album.create", &json!({"name": "Mine", "addSelected": true})).unwrap()["id"].as_u64().unwrap();
    s.execute("album.setPhotoOrder", &json!({"album": a, "ids": [ids[3], ids[2], ids[1], ids[0]]})).unwrap();
    s.source = LibrarySource::Album(lcc_catalog::AlbumId(a));
    assert!(s.custom_order_source().is_some(), "a collection with its own order");
    s.show_ranked(vec![PhotoId(ids[0]), PhotoId(ids[1])], 1);
    assert!(s.custom_order_source().is_none(), "a drag would bake the rank into the collection's order");
    // choosing Custom Order leaves best match, like any sort: the same two photos in the collection's own order
    s.execute("library.sort", &json!({"key": "custom"})).unwrap();
    assert!(!s.filter.ordered_only);
    assert_eq!(s.visible_cloned().iter().map(|p| p.0).collect::<Vec<_>>(), vec![ids[1], ids[0]]);
    s.execute("library.sort", &json!({"key": "captureDate"})).unwrap();
    // the collection's order is untouched
    s.execute("library.clearFilter", &json!({})).unwrap();
    assert!(s.custom_order_source().is_some());
    s.execute("library.sort", &json!({"key": "custom"})).unwrap();
    assert_eq!(s.visible_cloned().iter().map(|p| p.0).collect::<Vec<_>>(), vec![ids[3], ids[2], ids[1], ids[0]]);
}

#[test]
fn recently_added_keeps_its_own_order_and_its_collapsed_stacks() {
    let mut s = demo();
    s.source = LibrarySource::RecentlyAdded;
    let ids = s.visible_cloned();
    let stacked: Vec<u64> = ids.iter().take(3).map(|p| p.0).collect();
    s.execute("stack.group", &json!({"ids": stacked, "collapsed": true})).unwrap();
    let own_order = s.visible_cloned();
    assert_eq!(own_order.iter().filter(|p| stacked.contains(&p.0)).count(), 1, "collapsed: one member shows");
    let list = ranking(&mut s, 6);
    let mut with_stack = list.clone();
    with_stack.extend(stacked.iter().map(|i| PhotoId(*i)));
    s.show_ranked(with_stack, 1);
    // the grid groups by import day: the rank sort is not applied there (the command says so: `rankHonoured`),
    // and since the rank did not reorder anything, the stack stays collapsed as it is in every other view
    let shown = s.visible_cloned();
    assert_eq!(shown.iter().filter(|p| stacked.contains(&p.0)).count(), 1, "the stack is still collapsed");
    assert!(s.filter.ordered_only, "the flag is on, the order simply is the source's own");
}

#[test]
fn a_list_set_through_a_command_is_one_undoable_view_step() {
    // (the ranked view made by `detector.show` itself, its undo and its redo, are in `tests_ml_detect`, which has the
    // detector to run; this is the plain `only` list through the command runner, which `show` shares)
    let mut s = demo();
    let before = s.visible_cloned();
    let list = ranking(&mut s, 5);
    s.execute("library.filter", &json!({"only": list.iter().map(|p| p.0).collect::<Vec<_>>()})).unwrap();
    assert_eq!(s.visible_cloned().len(), 5);
    s.execute("edit.undo", &json!({})).unwrap();
    assert_eq!(s.visible_cloned(), before);
}
